from __future__ import annotations

import itertools
import logging
import math
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass, fields

import cv2
import numpy as np


from .perspective import wire_perspective
from .tracking import FretboardTracker, project_points, usable_from_gaps

logger = logging.getLogger(__name__)

SEMITONE_RATIO = 2.0 ** (-1.0 / 12.0)
FALLBACK_KEYPOINT_CONF = 0.3


@dataclass
class FretGeometryConfig:
    # --- детекция / фильтры ---
    min_frets: int = 4
    max_fret: int = 24
    min_confidence: float = 0.25
    min_keypoint_visibility: float = 0.2
    min_length_px: float = 8.0
    min_length_ratio: float = 0.5
    max_length_ratio: float = 1.8
    max_angle_deg: float = 15.0
    dup_ratio: float = 0.07
    axis_thresh_ratio: float = 0.25
    min_gap_ratio: float = 0.6
    # Сторона нулевого порожка в кадре: right/left/bottom/top — направление нумерации фиксировано;
    # auto — определять по тренду зазоров (на коротком участке шумно, возможны «зеркальные» кадры).
    nut_side: str = "right"
    # Гитара занимает большую часть кадра, nut справа: лады ближе друг к другу этого расстояния
    # (в пикселях кадра) не используются при построении сетки.
    min_fret_gap_px: float = 14.0
    # Приоритет ладов ближе к nut (справа): вес score растёт от 1 (самый левый) до 1 + right_priority.
    right_priority: float = 3.0
    # --- модель грифа ---
    first_is_nut: bool = False
    first_fret_number: int | None = None
    scale_length_mm: float = 650.0
    board_width_mm: float = 48.0
    rect_h: float = 48.0
    string_margin: float = 0.05
    anchor_pool: int = 12
    anchor_size: int = 4
    max_anchors: int = 8
    max_hypotheses: int = 600
    # допуск совпадения лада с моделью: доля локального зазора между ладами в кадре, в пределах [min, max] px
    inlier_gap_ratio: float = 0.2
    inlier_min_px: float = 2.5
    inlier_max_px: float = 8.0
    # штраф за предсказанный лад без детекции внутри найденного участка (густые сетки проигрывают)
    unmatched_penalty: float = 0.5
    unmatched_tolerance: float = 0.3
    # допустимое отношение локального масштаба вдоль грифа у 1-го и 12-го лада (защита от вырожденных моделей)
    max_perspective_ratio: float = 2.5
    # проверять и вариант «первые зазоры — два лада» (детектор пропускает каждый второй лад)
    try_double_step: bool = True
    # бонус гипотезе, продолжающей предыдущую модель трекера
    prior_bonus: float = 0.1
    align_wires: bool = True
    parallel_iterations: int = 5
    parallel_strength: float = 0.5
    seed: int = 42
    # --- нулевой порожек ---
    nut_lock: bool = True
    max_number_shift: int = 6
    nut_match_px: float = 60.0
    # Необязательно: примерная x-координата nut в кадре (px) для нумерации ладов в начале видео,
    # если первые лады закрыты. None — считать первый найденный порожек ладом 1.
    nut_prior_x: float | None = None
    # --- временное сглаживание и ограничение движения ---
    max_mean_error_px: float = 8.0
    max_misses: int = 15
    max_age_s: float = 0.5
    require_anchor: bool = False
    max_speed_px_s: float = 600.0
    gate_slack_px: float = 15.0
    max_dt_s: float = 1.0
    reacquire_updates: int = 5
    reacquire_min_inliers: int = 6
    filter_min_cutoff_hz: float = 2.0
    filter_beta: float = 0.02
    # опорные точки трекера: track_count ладов от 0 до track_last_fret, обе кромки (нулевой порожек — всегда)
    track_last_fret: int = 20
    track_count: int = 6
    # накопление детекций по времени и сетка до full_grid_max_fret
    pool_window_s: float = 3.0
    pool_min_frets: int = 6
    full_grid_max_fret: int = 21
    full_grid_sigma_px: float = 3.0
    # множитель к jackknife-оценке разброса (она занижает систематическую ошибку)
    full_grid_sigma_scale: float = 3.0
    nut_min_cutoff_hz: float = 0.3
    nut_beta: float = 0.005
    nut_x_deadband_px: float = 3.0
    nut_max_lag_px: float = 12.0

    @classmethod
    def from_settings(cls, fret_settings, **overrides) -> "FretGeometryConfig":
        """fret_settings — settings.ml_pipeline_settings.fret; None -> значение по умолчанию."""
        values = {}

        for item in fields(cls):
            value = getattr(fret_settings, item.name, None)
            values[item.name] = item.default if value is None else value

        values.update(overrides)

        return cls(**values)


def resolve_start_number(cfg: FretGeometryConfig) -> int:
    if cfg.first_is_nut:
        return 0

    if cfg.first_fret_number is not None:
        return int(cfg.first_fret_number)

    return 1


@dataclass(eq=False)
class Fret:
    left_point: np.ndarray
    right_point: np.ndarray
    confidence: float = 1.0
    visibility: tuple = (1.0, 1.0)
    fallback: bool = False
    priority: float = 1.0
    fret_index: int = 0
    fret_number: int | None = None
    reproj_error_px: float | None = None
    reject_reason: str | None = None

    @property
    def center(self) -> np.ndarray:
        return (self.left_point + self.right_point) / 2.0

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.right_point - self.left_point))

    @property
    def score(self) -> float:
        confidence = float(np.clip(self.confidence, 0.0, 1.0))
        visibility = float(np.clip(np.mean(self.visibility), 0.05, 1.0))
        return confidence * visibility * self.priority

    def copy(self) -> "Fret":
        return Fret(
            left_point=self.left_point.copy(),
            right_point=self.right_point.copy(),
            confidence=self.confidence,
            visibility=self.visibility,
            fallback=self.fallback,
            priority=self.priority,
            fret_index=self.fret_index,
            fret_number=self.fret_number,
            reproj_error_px=self.reproj_error_px,
            reject_reason=self.reject_reason,
        )


@dataclass
class BoardModel:
    scale_length: float
    width: float

    def position(self, fret_number: float) -> float:
        return self.scale_length * (1.0 - 2.0 ** (-fret_number / 12.0))

    def rect_points(self, fret_number: float) -> tuple[np.ndarray, np.ndarray]:
        position = self.position(fret_number)
        return (
            np.array([position, 0.0], dtype=np.float64),
            np.array([position, self.width], dtype=np.float64),
        )


def reject(fret: Fret, reason: str, rejected: list) -> None:
    fret.reject_reason = reason
    rejected.append(fret)


def require_enough(frets: list, stage: str, cfg: FretGeometryConfig) -> None:
    if len(frets) < cfg.min_frets:
        raise RuntimeError(
            f"Only {len(frets)} frets left after '{stage}', need {cfg.min_frets}."
        )


# ---------- Stage 1: confidence / visibility / length ----------

def filter_candidates(frets: list, cfg: FretGeometryConfig) -> tuple[list, list]:
    accepted, rejected = [], []

    for fret in frets:
        if not np.all(np.isfinite(np.concatenate([fret.left_point, fret.right_point]))):
            continue

        if fret.confidence < cfg.min_confidence:
            reject(fret, "low_confidence", rejected)
        elif min(fret.visibility) < cfg.min_keypoint_visibility:
            reject(fret, "low_keypoint_visibility", rejected)
        elif fret.length < cfg.min_length_px:
            reject(fret, "too_short", rejected)
        else:
            accepted.append(fret)

    return accepted, rejected


# ---------- Stage 2: consistent endpoint orientation ----------

def orient_frets(frets: list) -> None:
    directions = np.array([f.right_point - f.left_point for f in frets])
    reference = directions[np.argmax(np.linalg.norm(directions, axis=1))]

    for _ in range(2):
        signs = np.sign(directions @ reference)
        signs[signs == 0] = 1.0
        reference = np.median(directions * signs[:, None], axis=0)

    dominant = 0 if abs(reference[0]) >= abs(reference[1]) else 1

    if reference[dominant] < 0:
        reference = -reference

    for fret, direction in zip(frets, directions):
        if direction @ reference < 0:
            fret.left_point, fret.right_point = fret.right_point, fret.left_point
            fret.visibility = (fret.visibility[1], fret.visibility[0])


# ---------- Stage 3: geometry filter (length, angle) ----------

def geometry_filter(frets: list, cfg: FretGeometryConfig) -> tuple[list, list, float]:
    lengths = np.array([f.length for f in frets])
    median_length = float(np.median(lengths))

    angles = np.array(
        [
            math.atan2(
                f.right_point[1] - f.left_point[1],
                f.right_point[0] - f.left_point[0],
            )
            for f in frets
        ]
    )

    mean_angle = math.atan2(np.sin(angles).mean(), np.cos(angles).mean())
    max_angle = math.radians(cfg.max_angle_deg)

    kept, rejected = [], []

    for fret, length, angle in zip(frets, lengths, angles):
        ratio = length / median_length
        deviation = abs(math.atan2(math.sin(angle - mean_angle), math.cos(angle - mean_angle)))

        if ratio < cfg.min_length_ratio or ratio > cfg.max_length_ratio:
            reject(fret, "bad_length", rejected)
        elif deviation > max_angle:
            reject(fret, "bad_angle", rejected)
        else:
            kept.append(fret)

    return kept, rejected, median_length


# ---------- Stage 3b: priority of frets closer to the nut ----------

NUT_SIDES = {"right": (0, 1.0), "left": (0, -1.0), "bottom": (1, 1.0), "top": (1, -1.0)}


def assign_priority(frets: list, cfg: FretGeometryConfig) -> None:
    if cfg.nut_side not in NUT_SIDES:
        return

    axis, sign = NUT_SIDES[cfg.nut_side]
    coords = np.array([f.center[axis] * sign for f in frets])
    low, span = coords.min(), coords.max() - coords.min()

    for fret, coord in zip(frets, coords):
        relative = (coord - low) / span if span > 1e-6 else 0.0
        fret.priority = 1.0 + cfg.right_priority * float(relative)


# ---------- Stage 4: duplicates / minimum distance between frets ----------

def remove_duplicates(frets: list, median_length: float, cfg: FretGeometryConfig):
    kept, rejected = [], []
    min_distance = max(cfg.dup_ratio * median_length, cfg.min_fret_gap_px)

    for fret in sorted(frets, key=lambda f: f.score, reverse=True):
        too_close = any(
            np.linalg.norm(fret.center - other.center) < min_distance
            for other in kept
        )

        if too_close:
            reject(fret, "duplicate", rejected)
        else:
            kept.append(fret)

    return kept, rejected


# ---------- Stage 5: robust neck axis (RANSAC) ----------

def robust_axis_filter(frets: list, median_length: float, cfg: FretGeometryConfig):
    centers = np.array([f.center for f in frets])
    threshold = cfg.axis_thresh_ratio * median_length

    best = None

    for i, j in itertools.combinations(range(len(frets)), 2):
        direction = centers[j] - centers[i]
        norm = np.linalg.norm(direction)

        if norm < 1e-6:
            continue

        direction = direction / norm
        normal = np.array([-direction[1], direction[0]])
        distances = np.abs((centers - centers[i]) @ normal)
        inliers = distances < threshold
        key = (int(inliers.sum()), -float(distances[inliers].sum()))

        if best is None or key > best[0]:
            best = (key, inliers)

    inliers = best[1] if best is not None else np.ones(len(frets), dtype=bool)

    for _ in range(2):
        points = centers[inliers]
        origin = points.mean(axis=0)
        covariance = (points - origin).T @ (points - origin)
        _, eigenvectors = np.linalg.eigh(covariance)
        axis = eigenvectors[:, -1]
        normal = np.array([-axis[1], axis[0]])
        inliers = np.abs((centers - origin) @ normal) < threshold

    kept, rejected = [], []

    for fret, is_inlier in zip(frets, inliers):
        if is_inlier:
            kept.append(fret)
        else:
            reject(fret, "off_neck_axis", rejected)

    return kept, rejected


# ---------- Stage 6: ordering from the nut ----------

def project_along_axis(frets: list) -> np.ndarray:
    centers = np.array([f.center for f in frets])
    direction = centers[-1] - centers[0]
    direction = direction / max(np.linalg.norm(direction), 1e-9)
    return (centers - centers[0]) @ direction


def order_from_nut(frets: list, cfg: FretGeometryConfig) -> list:
    """Сортировка вдоль грифа так, чтобы первым шёл лад у нулевого порожка.

    Для фиксированной стороны (nut_side = right/left/top/bottom) направление берётся из неё,
    а не из тренда зазоров: на коротком участке тренд почти равномерен и «переворачивается» шумом.
    """
    centers = np.array([f.center for f in frets])
    origin = centers.mean(axis=0)
    covariance = (centers - origin).T @ (centers - origin)
    _, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, -1]

    order = np.argsort((centers - origin) @ axis)
    frets = [frets[i] for i in order]
    positions = ((centers - origin) @ axis)[order]

    if cfg.nut_side in NUT_SIDES:
        axis_index, sign = NUT_SIDES[cfg.nut_side]
        reverse = frets[0].center[axis_index] * sign < frets[-1].center[axis_index] * sign
    else:
        gaps = np.diff(positions)
        k = min(3, max(1, len(gaps) // 2))
        reverse = gaps[:k].mean() < gaps[-k:].mean()

    return frets[::-1] if reverse else frets


# ---------- Stage 7: spacing validation ----------

def gap_sequence(frets: list, first_steps: int = 1) -> tuple[list[int], list[float], list[float]]:
    """first_steps — сколько ладов, по предположению, содержат первые зазоры (1 или 2)."""
    gaps = np.maximum(np.diff(project_along_axis(frets)), 1e-6)
    last_step_gap = float(np.median(gaps[:3])) / sum(SEMITONE_RATIO ** j for j in range(1, first_steps + 1))

    steps, ratios, costs = [0], [], []

    for gap in gaps:
        best_m, best_cost = 1, float("inf")

        for m in (1, 2, 3, 4):
            predicted = last_step_gap * sum(SEMITONE_RATIO ** j for j in range(1, m + 1))
            cost = abs(math.log(gap / predicted))

            if cost < best_cost:
                best_m, best_cost = m, cost

        ratios.append(float(gap / (last_step_gap * SEMITONE_RATIO)))
        costs.append(float(best_cost))
        steps.append(steps[-1] + best_m)
        last_step_gap = float(
            gap
            * SEMITONE_RATIO ** best_m
            / sum(SEMITONE_RATIO ** j for j in range(1, best_m + 1))
        )

    return steps, ratios, costs


def flagged_gaps(frets: list, cfg: FretGeometryConfig) -> list[int]:
    _, ratios, _ = gap_sequence(frets)
    return [i for i, ratio in enumerate(ratios) if ratio < cfg.min_gap_ratio]


def sequence_cost(frets: list, cfg: FretGeometryConfig) -> tuple[int, float]:
    _, ratios, costs = gap_sequence(frets)
    flagged = sum(1 for ratio in ratios if ratio < cfg.min_gap_ratio)
    return flagged, float(sum(costs))


def spacing_validation(frets: list, cfg: FretGeometryConfig) -> tuple[list, list]:
    frets = list(frets)
    rejected = []

    while len(frets) > max(cfg.min_frets, 4):
        flagged = flagged_gaps(frets, cfg)

        if not flagged:
            break

        i = flagged[0]
        options = []

        for victim in (frets[i], frets[i + 1]):
            remaining = [f for f in frets if f is not victim]
            flagged_count, total_cost = sequence_cost(remaining, cfg)
            options.append((flagged_count, round(total_cost, 3), victim.score, victim))

        victim = min(options, key=lambda option: option[:3])[3]
        frets.remove(victim)
        reject(victim, "spacing_violation", rejected)

    return frets, rejected


def estimate_steps(frets: list, first_steps: int = 1) -> list[int]:
    return gap_sequence(frets, first_steps)[0]


# ---------- Stage 8: fret-model hypotheses (best 4-8 anchors) ----------

def fit_homography(source: np.ndarray, destination: np.ndarray, *, check_condition=True):
    homography, _ = cv2.findHomography(
        np.asarray(source, dtype=np.float64),
        np.asarray(destination, dtype=np.float64),
        0,
    )

    if homography is None or not np.all(np.isfinite(homography)):
        return None

    if abs(homography[2, 2]) > 1e-12:
        homography = homography / homography[2, 2]

    if check_condition and np.linalg.cond(homography) > 1e12:
        return None

    return homography


def anchor_correspondences(frets, indices, fret_numbers, board):
    source, destination = [], []

    for index, number in zip(indices, fret_numbers):
        left_rect, right_rect = board.rect_points(number)
        source += [left_rect, right_rect]
        destination += [frets[index].left_point, frets[index].right_point]

    return np.array(source), np.array(destination)


def model_gaps(homography: np.ndarray, board: BoardModel, cfg: FretGeometryConfig) -> np.ndarray:
    """Расстояния в кадре между соседними ладами (по центру грифа): gaps[k - 1] между ладами k - 1 и k."""
    numbers = np.arange(0, cfg.max_fret + 1)
    positions = board.scale_length * (1.0 - 2.0 ** (-numbers / 12.0))
    middle = np.stack([positions, np.full(len(numbers), board.width / 2.0)], axis=1)
    image = project_points(homography, middle)

    return np.linalg.norm(np.diff(image, axis=0), axis=1)


def max_usable_fret(homography: np.ndarray, board: BoardModel, cfg: FretGeometryConfig) -> int:
    return usable_from_gaps(model_gaps(homography, board, cfg), cfg)


def perspective_ratio(gaps: np.ndarray, board: BoardModel, cfg: FretGeometryConfig) -> float:
    """Отношение локального масштаба вдоль грифа (px на единицу rect) у 1-го и 12-го лада."""
    numbers = np.arange(0, cfg.max_fret + 1)
    positions = board.scale_length * (1.0 - 2.0 ** (-numbers / 12.0))
    scale = gaps / np.diff(positions)
    far = min(11, len(scale) - 1)

    return float(scale[0] / scale[far])


@dataclass
class FramePoints:
    centers: np.ndarray
    left: np.ndarray
    right: np.ndarray
    middle: np.ndarray
    edges: np.ndarray

    @classmethod
    def prepare(cls, frets, board, cfg):
        numbers = np.arange(cfg.max_fret + 1)
        positions = board.scale_length * (1.0 - 2.0 ** (-numbers / 12.0))
        middle = np.column_stack((positions, np.full(len(numbers), board.width / 2)))
        edges = np.array([board.rect_points(int(n)) for n in numbers])
        return cls(np.array([f.center for f in frets]),
                   np.array([f.left_point for f in frets]),
                   np.array([f.right_point for f in frets]), middle, edges)


def evaluate_model(homography, frets, board, k_min, cfg, prior: bool = False, *, points=None):
    if points is None:
        points = FramePoints.prepare(frets, board, cfg)
    try:
        inverse = np.linalg.inv(homography)
    except np.linalg.LinAlgError:
        return None

    middle = project_points(homography, points.middle)
    gaps = np.linalg.norm(np.diff(middle, axis=0), axis=1)

    if not np.all(np.isfinite(gaps)):
        return None

    ratio_limit = cfg.max_perspective_ratio
    ratio = perspective_ratio(gaps, board, cfg)

    if not np.isfinite(ratio) or ratio > ratio_limit or ratio < 1.0 / ratio_limit:
        return None

    usable = usable_from_gaps(gaps, cfg)
    k_max = min(cfg.max_fret, usable)

    rect = project_points(inverse, points.centers)

    with np.errstate(all="ignore"):
        fraction = 1.0 - rect[:, 0] / board.scale_length
        valid = np.isfinite(fraction) & (fraction > 1e-3)
        k_float = -12.0 * np.log2(np.where(valid, fraction, 1.0))

    k = np.rint(np.nan_to_num(k_float, nan=-999.0)).astype(int)
    valid &= (k >= k_min) & (k <= k_max)

    clipped = np.clip(k, 0, cfg.max_fret)
    predicted = project_points(homography, points.edges[clipped]).reshape(-1, 2, 2)
    errors = 0.5 * (
        np.linalg.norm(predicted[:, 0] - points.left, axis=1)
        + np.linalg.norm(predicted[:, 1] - points.right, axis=1)
    )
    errors = np.where(valid & np.isfinite(errors), errors, np.inf)

    # допуск зависит от локального зазора между ладами: густая сетка не может «объяснить» всё подряд
    local_gap = gaps[np.clip(clipped - 1, 0, len(gaps) - 1)]
    thresholds = np.clip(cfg.inlier_gap_ratio * local_gap, cfg.inlier_min_px, cfg.inlier_max_px)
    mask = errors < thresholds

    # Keep the first minimum-error observation for each wire.
    winners = {}
    for index in np.flatnonzero(mask):
        number = k[index]
        previous = winners.get(number)
        if previous is not None:
            if errors[index] >= errors[previous]:
                mask[index] = False
                continue
            mask[previous] = False
        winners[number] = index

    matched = np.flatnonzero(mask)
    weight = float(sum(frets[i].priority for i in matched))
    penalty = 0.0

    if len(matched) >= 2:
        numbers_matched = k[matched]
        span = int(numbers_matched.max() - numbers_matched.min() + 1)
        unmatched = span - len(matched)
        excess = max(0, unmatched - int(cfg.unmatched_tolerance * span))
        penalty = cfg.unmatched_penalty * (weight / len(matched)) * excess

    score = weight - penalty
    selection_score = score * (1.0 + cfg.prior_bonus) if (prior and score > 0) else score

    return {
        "homography": homography,
        "mask": mask,
        "k": k,
        "errors": errors,
        "usable": usable,
        "count": int(mask.sum()),
        "weight": weight,
        "penalty": penalty,
        "score": score,
        "selection_score": selection_score,
        "median_threshold": float(np.median(thresholds)),
        "perspective_ratio": ratio,
        "sum_error": float(errors[mask].sum()),
    }


def score_bounds(matrices, points, weights, cfg, k_min=0):
    """Conservative upper score and minimum error if every possible wire matches.

    Use the same projected local gaps as evaluate_model. Relax the inverse
    projection and one-to-one assignment, so the bound can only overestimate
    the weight. The error bound applies only when dropping even one possible
    wire would lose on score.
    """
    if cfg.unmatched_penalty < 0:
        return np.full(len(matrices), np.inf), np.zeros(len(matrices))
    grid = np.concatenate((points.edges.reshape(-1, 2), points.middle))
    projections = np.array([project_points(h, grid) for h in matrices])
    edges = projections[:, :2 * len(points.edges)]
    middle = projections[:, 2 * len(points.edges):]
    gaps = np.linalg.norm(np.diff(middle, axis=1), axis=2)
    local_gap = np.concatenate((gaps[:, :1], gaps), axis=1)
    limits = np.clip(cfg.inlier_gap_ratio * local_gap, cfg.inlier_min_px, cfg.inlier_max_px)
    usable = np.logical_and.accumulate(gaps >= cfg.min_fret_gap_px - 1e-8, axis=1)
    limits[:, 1:][~usable] = -1.
    limits[:, :k_min] = -1.

    def distances(projected, observed):
        dx = projected[:, :, None, 0] - observed[:, 0]
        dy = projected[:, :, None, 1] - observed[:, 1]
        return np.sqrt(dx * dx + dy * dy)

    errors = distances(edges[:, ::2], points.left)
    errors += distances(edges[:, 1::2], points.right)
    errors *= .5
    possible = (errors <= limits[:, :, None] + 1e-6).any(axis=1)
    lower_error = np.where(possible, errors.min(axis=1), 0.).sum(axis=1)
    return possible @ weights, lower_error


@lru_cache(maxsize=32)
def _anchor_sets(pool: tuple, anchor_size: int, limit: int, variants: int, seed: int):
    """Cache only immutable index tuples. Preserve the seeded sampling order."""
    budget = max(1, limit // variants)
    rng = np.random.default_rng(seed)
    if math.comb(len(pool), anchor_size) <= 4 * budget:
        all_subsets = list(itertools.combinations(pool, anchor_size))
    else:
        sampled = set()
        for _ in range(40 * budget):
            sampled.add(tuple(sorted(rng.choice(pool, size=anchor_size, replace=False).tolist())))
            if len(sampled) >= 4 * budget:
                break
        all_subsets = sorted(sampled)
    if len(all_subsets) <= budget:
        return (tuple(all_subsets),) * variants
    result = []
    for _ in range(variants):
        chosen = rng.choice(len(all_subsets), size=budget, replace=False)
        result.append(tuple(all_subsets[i] for i in sorted(chosen)))
    return tuple(result)


def find_fret_model(frets, steps_variants, board, cfg, prior_homography=None):
    start_number = resolve_start_number(cfg)
    k_min = 0 if start_number == 0 else 1

    points = FramePoints.prepare(frets, board, cfg)
    endpoints = np.stack((points.left, points.right), axis=1)
    best, tried, used_prior = None, 0, False

    def key_of(evaluation, refined: bool = False):
        # бонус предыдущей модели участвует только в выборе гипотезы, но не в уточнении по текущим детекциям
        score = evaluation["score"] if refined else evaluation["selection_score"]
        return (round(score, 6), -evaluation["sum_error"])

    if prior_homography is not None:
        evaluation = evaluate_model(prior_homography, frets, board, k_min, cfg, prior=True, points=points)

        if evaluation is not None and evaluation["count"] >= cfg.min_frets:
            best, used_prior = (key_of(evaluation), evaluation), True

    # Only the prior can exceed the sum of all positive weights. Keep ties
    # in the search because reprojection error is the secondary criterion.
    weights = np.array([max(0.0, f.priority) for f in frets])
    upper_bound = sum(weights)
    minimum_weight = float(weights.min())
    if best and cfg.unmatched_penalty >= 0 and best[0][0] > round(upper_bound, 6):
        steps_variants = ()

    pruned = 0
    groups = ()
    if steps_variants:
        ranked_pool = sorted(range(len(frets)), key=lambda i: frets[i].score, reverse=True)
        pool = tuple(sorted(ranked_pool[:cfg.anchor_pool]))
        groups = _anchor_sets(pool, min(cfg.anchor_size, len(pool)), cfg.max_hypotheses,
                              len(steps_variants), cfg.seed)
    for steps, subsets in zip(steps_variants, groups):
        def candidates():
            for subset in subsets:
                numbers = [start_number + steps[i] for i in subset]
                if numbers[-1] > cfg.max_fret:
                    continue
                source = points.edges[numbers].reshape(-1, 2)
                destination = endpoints[list(subset)].reshape(-1, 2)
                matrix = fit_homography(source, destination, check_condition=False)
                if matrix is not None:
                    yield matrix

        for batch in itertools.batched(candidates(), 64):
            bounds, floors = score_bounds(batch, points, weights, cfg, k_min)
            for homography, bound, floor in zip(batch, bounds, floors):
                if best is not None:
                    best_score, negative_error = best[0]
                    cannot_win = bound + 1e-6 < best_score
                    must_match_all = bound - minimum_weight + 1e-6 < best_score
                    if cannot_win or (must_match_all and round(float(bound), 6) == best_score
                                      and floor > -negative_error + 1e-6):
                        pruned += 1
                        continue
                if np.linalg.cond(homography) > 1e12:
                    continue
                evaluation = evaluate_model(homography, frets, board, k_min, cfg, points=points)
                tried += 1
                if evaluation is None:
                    continue
                key = key_of(evaluation)
                if best is None or key > best[0]:
                    best, used_prior = (key, evaluation), False

    if best is None:
        raise RuntimeError("No consistent fret model found.")

    evaluation = best[1]

    for _ in range(3):
        indices = np.flatnonzero(evaluation["mask"])

        if len(indices) < 3:
            break

        ranked = sorted(
            indices,
            key=lambda i: frets[i].score / (1.0 + evaluation["errors"][i] / max(evaluation["median_threshold"], 1e-6)),
            reverse=True,
        )[: max(cfg.max_anchors - 2, 2)]

        # опорные лады должны покрывать весь гриф: иначе экстраполяция к nut и бриджу неточна
        by_number = sorted(indices, key=lambda i: evaluation["k"][i])

        for extreme in (by_number[0], by_number[-1]):
            if extreme not in ranked:
                ranked.append(extreme)

        numbers = [int(evaluation["k"][i]) for i in ranked]
        source, destination = anchor_correspondences(frets, ranked, numbers, board)
        homography = fit_homography(source, destination)

        if homography is None:
            break

        candidate = evaluate_model(homography, frets, board, k_min, cfg, points=points)

        if candidate is None:
            break

        if key_of(candidate, True) > key_of(evaluation, True):
            evaluation = candidate
        else:
            break

    info = {
        "hypotheses_tried": tried,
        "hypotheses_pruned": pruned,
        "inlier_threshold_px": evaluation["median_threshold"],
        "unmatched_penalty": round(evaluation["penalty"], 3),
        "perspective_ratio": round(evaluation["perspective_ratio"], 3),
        "prior_model_used": used_prior,
    }

    return evaluation, info


# ---------- Nut anchoring: fix absolute fret numbering by the tracked nut ----------

def number_shift_matrix(delta: int, board: BoardModel) -> np.ndarray:
    # exact re-parametrisation: pos(k + delta) = L(1 - r) + r * pos(k), r = 2^(-delta/12)
    r = 2.0 ** (-delta / 12.0)
    matrix = np.eye(3)
    matrix[0, 0] = 1.0 / r
    matrix[0, 2] = -board.scale_length * (1.0 - r) / r
    return matrix


def choose_number_shift(rect_to_image, board, numbers, nut_hint, cfg, k_min):
    low, high = min(numbers), max(numbers)
    best = None

    for delta in range(-cfg.max_number_shift, cfg.max_number_shift + 1):
        if low + delta < k_min or high + delta > cfg.max_fret:
            continue

        shifted = rect_to_image @ number_shift_matrix(delta, board)
        nut = project_points(shifted, [(0.0, 0.0), (0.0, board.width)])
        error = float(np.linalg.norm(nut - nut_hint, axis=1).mean()) + 1e-3 * abs(delta)

        if best is None or error < best[0]:
            best = (error, delta)

    return best if best is not None else (None, 0)


# ---------- Alignment (used for drawing only) ----------

def correct_parallelism(frets: list, iterations: int, strength: float) -> list:
    corrected = [fret.copy() for fret in frets]

    for _ in range(iterations):
        angles = np.array(
            [
                math.atan2(
                    f.right_point[1] - f.left_point[1],
                    f.right_point[0] - f.left_point[0],
                )
                for f in corrected
            ]
        )

        mean_angle = math.atan2(np.sin(angles).mean(), np.cos(angles).mean())

        for fret, angle in zip(corrected, angles):
            deviation = math.atan2(math.sin(angle - mean_angle), math.cos(angle - mean_angle))
            rotation = -deviation * strength

            center = fret.center
            rotation_matrix = np.array(
                [
                    [math.cos(rotation), -math.sin(rotation)],
                    [math.sin(rotation), math.cos(rotation)],
                ]
            )

            fret.left_point = center + rotation_matrix @ (fret.left_point - center)
            fret.right_point = center + rotation_matrix @ (fret.right_point - center)

    return corrected


# ---------- Public API ----------

def wire_dict(fret: Fret) -> dict:
    return {
        "top": fret.left_point.astype(float),
        "bottom": fret.right_point.astype(float),
        "mid": fret.center.astype(float),
        "conf": round(float(fret.confidence), 3),
        "fret_number": fret.fret_number,
        "fallback": fret.fallback,
    }


def build_fretboard_model(frets: list, cfg: FretGeometryConfig, nut_hint=None, prior=None) -> dict | None:
    try:
        return _build(frets, cfg, nut_hint, prior)
    except RuntimeError as error:
        logger.debug("Fretboard geometry skipped: %s", error)
        return None


def _build(frets: list, cfg: FretGeometryConfig, nut_hint=None, prior=None) -> dict:
    frets = [fret.copy() for fret in frets]
    stats = {"detections": len(frets)}

    frets, rejected = filter_candidates(frets, cfg)
    stats["after_confidence"] = len(frets)
    require_enough(frets, "confidence filter", cfg)

    orient_frets(frets)

    frets, dropped, median_length = geometry_filter(frets, cfg)
    rejected += dropped
    stats["after_geometry"] = len(frets)
    require_enough(frets, "geometry filter", cfg)

    assign_priority(frets, cfg)

    frets, dropped = remove_duplicates(frets, median_length, cfg)
    rejected += dropped
    stats["after_duplicates"] = len(frets)
    require_enough(frets, "duplicate / min distance", cfg)

    frets, dropped = robust_axis_filter(frets, median_length, cfg)
    rejected += dropped
    stats["after_axis"] = len(frets)
    require_enough(frets, "neck axis filter", cfg)

    frets = order_from_nut(frets, cfg)

    frets, dropped = spacing_validation(frets, cfg)
    rejected += dropped
    stats["after_spacing"] = len(frets)
    require_enough(frets, "spacing validation", cfg)

    variants = [estimate_steps(frets, 1)]

    if cfg.try_double_step:
        doubled = estimate_steps(frets, 2)

        if doubled != variants[0]:
            variants.append(doubled)

    unit = cfg.rect_h / cfg.board_width_mm
    board = BoardModel(cfg.scale_length_mm * unit, float(cfg.rect_h))

    evaluation, model_info = find_fret_model(frets, variants, board, cfg, prior)

    accepted = []

    for index, fret in enumerate(frets):
        if evaluation["mask"][index]:
            fret.fret_number = int(evaluation["k"][index])
            fret.reproj_error_px = float(evaluation["errors"][index])
            accepted.append(fret)
        elif int(evaluation["k"][index]) > evaluation["usable"]:
            reject(fret, "too_dense", rejected)
        else:
            reject(fret, "inconsistent_with_fret_model", rejected)

    stats["after_model"] = len(accepted)
    require_enough(accepted, "fret model", cfg)

    accepted.sort(key=lambda f: f.fret_number)

    rect_to_image = evaluation["homography"]

    # Привязка нумерации к зафиксированному нулевому порожку: если первый видимый порожек
    # в этом кадре другой, номера сдвигаются так, чтобы nut остался на месте.
    number_shift, nut_error, nut_lock_status = 0, None, "none"

    hint, from_prior = nut_hint, False

    if cfg.nut_lock and hint is None and cfg.nut_prior_x is not None:
        current_nut = project_points(rect_to_image, [(0.0, 0.0), (0.0, board.width)])
        hint = np.array([[cfg.nut_prior_x, current_nut[0, 1]], [cfg.nut_prior_x, current_nut[1, 1]]])
        from_prior = True

    if cfg.nut_lock and hint is not None:
        k_min = 0 if resolve_start_number(cfg) == 0 else 1
        error, delta = choose_number_shift(
            rect_to_image, board, [f.fret_number for f in accepted], np.asarray(hint), cfg, k_min
        )

        # nut считается «найденным», только если совпадение заметно точнее расстояния между ладами
        gap_px = float(
            np.linalg.norm(
                project_points(rect_to_image, [(0.0, board.width / 2.0)])
                - project_points(rect_to_image, [(board.position(1), board.width / 2.0)])
            )
        )
        match_px = min(cfg.nut_match_px, 0.45 * gap_px)

        if error is not None and error <= match_px:
            nut_lock_status = "prior" if from_prior else "locked"

            if delta != 0:
                rect_to_image = rect_to_image @ number_shift_matrix(delta, board)

                for fret in accepted:
                    fret.fret_number += delta

                number_shift = delta
        else:
            nut_lock_status = "mismatch"

        nut_error = error

    # минимальное расстояние между ладами для итоговой сетки
    usable = max_usable_fret(rect_to_image, board, cfg)
    kept = []

    for fret in accepted:
        if fret.fret_number <= usable:
            kept.append(fret)
        else:
            reject(fret, "too_dense", rejected)

    accepted = kept
    stats["after_min_gap"] = len(accepted)
    require_enough(accepted, "minimum fret distance", cfg)

    for index, fret in enumerate(accepted, start=1):
        fret.fret_index = index

    image_to_rect = np.linalg.inv(rect_to_image)

    aligned = accepted

    if cfg.align_wires:
        aligned = correct_parallelism(accepted, cfg.parallel_iterations, cfg.parallel_strength)

    bounds = np.array([board.position(k) for k in range(0, usable + 1)])
    last_number = accepted[-1].fret_number
    end_u = bounds[min(last_number + 1, usable)]

    track_numbers = sorted({int(round(v)) for v in np.linspace(0, cfg.track_last_fret, max(cfg.track_count, 2))})
    track_rect = np.array(
        [[board.position(number), edge] for number in track_numbers for edge in (0.0, board.width)]
    )

    errors = np.array([f.reproj_error_px for f in accepted])

    diagnostics = {
        **stats,
        **model_info,
        "rejected_reasons": dict(Counter(f.reject_reason for f in rejected)),
        "first_fret_number": accepted[0].fret_number,
        "last_fret_number": last_number,
        "usable_fret": usable,
        "number_shift": number_shift,
        "nut_hint_error_px": nut_error,
        "nut_lock": nut_lock_status,
    }

    return {
        "H": image_to_rect,
        "Hinv": rect_to_image,
        "w": float(end_u),
        "h": float(board.width),
        "u": np.array([board.position(f.fret_number) for f in accepted]),
        "bounds": bounds,
        "usable_fret": usable,
        "string_margin": cfg.string_margin,
        "fret_numbers": [f.fret_number for f in accepted],
        "wires": [wire_dict(f) for f in aligned],
        "rejected": [{**wire_dict(f), "reason": f.reject_reason} for f in rejected],
        "track_rect": track_rect,
        "inlier_points": [
            (f.fret_number, f.left_point.copy(), f.right_point.copy(), f.priority) for f in accepted
        ],
        "quality": {
            "n_inliers": len(accepted),
            "n_candidates": len(frets),
            "mean_error_px": float(errors.mean()),
            "max_error_px": float(errors.max()),
        },
        "perspective": wire_perspective(accepted, board, rect_to_image),
        "diagnostics": diagnostics,
    }
