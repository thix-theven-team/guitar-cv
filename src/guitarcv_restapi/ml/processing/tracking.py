from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .filters import OneEuroFilter

if TYPE_CHECKING:
    from .fret_geometry import FretGeometryConfig


def project_points(homography: np.ndarray, points) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(array, homography).reshape(-1, 2)


def usable_from_gaps(gaps: np.ndarray, cfg: FretGeometryConfig) -> int:
    """Последний лад, расстояние до предыдущего которого в кадре >= min_fret_gap_px."""
    too_dense = np.flatnonzero(~np.isfinite(gaps) | (gaps < cfg.min_fret_gap_px))

    return int(too_dense[0]) if len(too_dense) else cfg.max_fret


# ---------- Online temporal tracking ----------

class FretboardTracker:
    """Онлайн-трекер положения грифа.

    Опорные точки: лады track_numbers (0 — нулевой порожек, до track_last_fret) по обеим кромкам;
    по ним H восстанавливается методом наименьших квадратов (при двух-трёх точках на гриф
    перспектива вдоль грифа определялась бы шумом). Для каждой точки: гейт по максимальной
    скорости -> One Euro фильтр -> ограничение шага. Горизонталь нулевого порожка фильтруется
    отдельно. Повторяющийся «невозможный» скачок принимается как смещение камеры, только если
    новая модель опирается на достаточно ладов.

    Дополнительно копит детекции ладов за pool_window_s и строит «полную сетку» (full_grid) до
    full_grid_max_fret с оценкой неопределённости каждого лада (jackknife).
    """

    def __init__(self, cfg: FretGeometryConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.fb: dict | None = None
        self.misses = 0
        self._state: np.ndarray | None = None
        self._filters = None
        self._last_t: float | None = None
        self._last_measured: np.ndarray | None = None
        self._velocity: np.ndarray | None = None
        self._tick = 0.0
        self._pending: np.ndarray | None = None
        self._pending_count = 0
        self._pool: dict[int, list] = {}

    @property
    def prior(self):
        """Последняя модель (rect -> image): её проверяют на новых детекциях раньше перебора."""
        return None if self.fb is None else self.fb["Hinv"]

    @property
    def nut_hint(self):
        return self.predict_nut(self._last_t)

    def predict_nut(self, now):
        """Extrapolate in pixels per second, including skipped pose frames."""
        if self._last_measured is None:
            return None
        horizon = min(max(now - self._last_t, 0.), self.cfg.max_age_s)
        return (self._last_measured[:2] + horizon * self._velocity[:2]).copy()

    def _clock(self, t):
        if t is not None:
            return float(t)

        self._tick += 1.0 / 30.0
        return self._tick

    def _new_filters(self, count: int):
        cfg = self.cfg
        filters = []

        for index in range(count):
            is_nut = index < 2
            filters.append(
                [
                    OneEuroFilter(
                        cfg.nut_min_cutoff_hz if (is_nut and axis == 0) else cfg.filter_min_cutoff_hz,
                        cfg.nut_beta if (is_nut and axis == 0) else cfg.filter_beta,
                    )
                    for axis in range(2)
                ]
            )

        return filters

    @staticmethod
    def _fit(source: np.ndarray, destination: np.ndarray):
        homography, _ = cv2.findHomography(source.astype(np.float64), destination.astype(np.float64), 0)

        if homography is None or not np.all(np.isfinite(homography)):
            return None

        if abs(homography[2, 2]) > 1e-12:
            homography = homography / homography[2, 2]

        return homography

    def _commit(self, fb_new: dict, points: np.ndarray, now: float, status: str) -> dict | None:
        rect_to_image = self._fit(fb_new["track_rect"], points)

        if rect_to_image is None:
            return self._miss("degenerate")

        fb = dict(fb_new)
        fb["Hinv"] = rect_to_image
        fb["H"] = np.linalg.inv(rect_to_image)
        fb["tracking"] = {
            "status": status,
            "misses": 0,
            "nut_top": [round(float(v), 1) for v in points[0]],
            "nut_bottom": [round(float(v), 1) for v in points[1]],
        }

        previous = self.fb if status == "tracked" else None
        lock = fb["diagnostics"]["nut_lock"]
        if fb.get("external_anchor") or lock == "prior":
            numbering = "anchored"
        elif lock == "locked" and previous and previous["numbering"] in ("anchored", "tracked"):
            numbering = "tracked"
        else:
            numbering = "relative"
        fb["numbering"] = numbering
        self.fb = fb
        self._state = points.copy()
        self._last_t = now
        self.misses = 0

        if previous and previous["numbering"] != "relative" and numbering == "relative":
            self._pool.clear()
        self._pool_add(fb_new, now)
        fb["full_grid"] = self._full_grid(fb_new["Hinv"])

        return fb

    def _start(self, fb_new: dict, points: np.ndarray, now: float, status: str) -> dict | None:
        self._filters = self._new_filters(len(points))

        for index in range(len(points)):
            for axis in range(2):
                self._filters[index][axis](float(points[index, axis]), 1.0 / 30.0)

        self._pending, self._pending_count = None, 0
        self._last_measured = points.copy()
        self._velocity = np.zeros_like(points)
        self._pool = {}

        return self._commit(fb_new, points, now, status)

    def _miss(self, status: str) -> dict | None:
        cfg = self.cfg
        self.misses += 1

        if self.fb is None:
            return None

        if cfg.max_misses and self.misses > cfg.max_misses:
            self.reset()
            return None

        self.fb = dict(self.fb)
        self.fb["tracking"] = {**self.fb.get("tracking", {}), "status": status, "misses": self.misses}

        return self.fb

    # ---------- накопление детекций и полная сетка ----------

    def _pool_add(self, fb_new: dict, now: float) -> None:
        """Store observed endpoints in board coordinates, including their residuals."""
        observations = fb_new["inlier_points"]
        horizon = now - self.cfg.pool_window_s
        if observations:
            endpoints = [[left, right] for _, left, right, _ in observations]
            rectified = project_points(fb_new["H"], endpoints).reshape(-1, 2, 2)
            for (number, *_), pair in zip(observations, rectified):
                self._pool.setdefault(int(number), []).append((now, pair))

        for number in list(self._pool):
            self._pool[number] = [e for e in self._pool[number] if e[0] >= horizon]
            if not self._pool[number]:
                del self._pool[number]

    def _full_grid(self, current_projection: np.ndarray) -> dict | None:
        cfg = self.cfg
        if len(self._pool) < cfg.pool_min_frets:
            return None

        unit = cfg.rect_h / cfg.board_width_mm
        scale_length, width = cfg.scale_length_mm * unit, float(cfg.rect_h)

        def position(number):
            return scale_length * (1.0 - 2.0 ** (-number / 12.0))

        numbers = sorted(self._pool)
        medians = [np.median([pair for _, pair in self._pool[n]], axis=0) for n in numbers]
        projected = project_points(current_projection, medians).reshape(-1, 2, 2)
        items = [(n, left, right) for n, (left, right) in zip(numbers, projected)]

        def fit(subset):
            source = np.array([[position(n), edge] for n, _, _ in subset for edge in (0.0, width)])
            destination = np.array([p for _, left, right in subset for p in (left, right)])
            return self._fit(source, destination)

        homography = fit(items)

        if homography is None:
            return None

        last = cfg.full_grid_max_fret
        mid = np.array([[position(n), width / 2.0] for n in range(0, last + 1)])
        base = project_points(homography, mid)

        samples = []

        for index in range(len(items)):
            reduced = fit(items[:index] + items[index + 1:])

            if reduced is not None:
                samples.append(project_points(reduced, mid))

        if len(samples) < 3:
            return None

        samples = np.array(samples)
        count = len(samples)
        mean = samples.mean(axis=0)
        sigma = cfg.full_grid_sigma_scale * np.sqrt((count - 1) / count * ((samples - mean) ** 2).sum(axis=(0, 2)))

        gaps = np.linalg.norm(np.diff(base, axis=0), axis=1)
        usable = int(min(last, usable_from_gaps(np.r_[gaps, np.full(max(cfg.max_fret - last, 0), np.inf)], cfg)))
        trusted = [n for n in range(0, usable + 1) if sigma[n] <= cfg.full_grid_sigma_px]

        return {
            "Hinv": homography,
            "sigma_px": sigma,
            "usable": usable,
            "trusted_mask": [n in trusted for n in range(last + 1)],
            "trusted_max": int(max(trusted)) if trusted else -1,
            "numbers": [n for n, _, _ in items],
        }

    # ---------- обновление ----------

    def expire(self, now: float) -> None:
        """Called on every frame, including frames skipped by the pose detector."""
        if self._last_t is not None and now - self._last_t > self.cfg.max_age_s + 1e-9:
            self.reset()

    def update(self, fb_new: dict | None, t: float | None = None) -> dict | None:
        cfg = self.cfg
        now = self._clock(t)
        self.expire(now)

        if fb_new is None:
            return self._miss("no_geometry")

        if fb_new["quality"]["mean_error_px"] > cfg.max_mean_error_px:
            return self._miss("bad_quality")

        new_points = project_points(fb_new["Hinv"], fb_new["track_rect"])

        if self._state is not None and fb_new.get("external_anchor") and (
            self.fb["numbering"] == "relative" or
            np.linalg.norm(new_points[:2] - self._last_measured[:2], axis=1).max() > cfg.nut_match_px
        ):
            return self._start(fb_new, new_points, now, "reanchored")

        if self._state is None:
            return self._start(fb_new, new_points, now, "init")

        dt = min(max(now - self._last_t, 1e-3), cfg.max_dt_s)
        allowed = cfg.max_speed_px_s * dt + cfg.gate_slack_px
        # гейт сравнивает с предыдущим ИЗМЕРЕНИЕМ (а не с отфильтрованным состоянием)
        distance = float(np.linalg.norm(new_points - self._last_measured, axis=1).max())

        if distance > allowed:
            # физически невозможный скачок: выброс, пока он не повторится стабильно
            if (
                self._pending is not None
                and float(np.linalg.norm(new_points - self._pending, axis=1).max()) <= 2.0 * cfg.gate_slack_px
            ):
                self._pending_count += 1
            else:
                self._pending_count = 1

            self._pending = new_points

            enough = len(fb_new["fret_numbers"]) >= cfg.reacquire_min_inliers

            if self._pending_count >= cfg.reacquire_updates and enough:
                return self._start(fb_new, new_points, now, "reacquired")

            return self._miss("gated")

        self._pending, self._pending_count = None, 0

        points = new_points.copy()

        for index in (0, 1):
            if abs(points[index, 0] - self._state[index, 0]) <= cfg.nut_x_deadband_px:
                points[index, 0] = self._state[index, 0]

        filtered = np.empty_like(points)

        for index in range(len(points)):
            for axis in range(2):
                filtered[index, axis] = self._filters[index][axis](float(points[index, axis]), dt)

        for index in (0, 1):                      # отставание nut по горизонтали ограничено
            lag = filtered[index, 0] - new_points[index, 0]

            if abs(lag) > cfg.nut_max_lag_px:
                filtered[index, 0] = new_points[index, 0] + math.copysign(cfg.nut_max_lag_px, lag)

        self._velocity = 0.5 * self._velocity + 0.5 * (new_points - self._last_measured) / dt
        self._last_measured = new_points.copy()

        step = filtered - self._state
        max_step = cfg.max_speed_px_s * dt + cfg.nut_max_lag_px
        norms = np.linalg.norm(step, axis=1, keepdims=True)
        filtered = self._state + step * np.minimum(1.0, max_step / np.maximum(norms, 1e-9))

        return self._commit(fb_new, filtered, now, "tracked")
