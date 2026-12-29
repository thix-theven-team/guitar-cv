from __future__ import annotations

import argparse
import json
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


ABSENT = "__absent__"
OFF_BOARD = "__off_board__"

MAX_FRET_BY_CLASS = {
    "Acoustic_guitar": 20,
    "Electric_guitar": 24,
    "Bass_guitar": 24,
}


@dataclass
class SmoothingConfig:
    window: int = 31              # окно (в обновлениях геометрии) для опорной траектории
    max_segment: int = 12         # самый длинный отрезок, который считается выбросом
    min_dev_px: float = 8.0       # минимальное отклонение от соседей, чтобы кадр считался выбросом
    mad_k: float = 4.0            # порог = max(min_dev_px, mad_k * робастный разброс)
    jump_factor: float = 1.5      # соседи отрезка расходятся больше -> это реальный скачок, не трогаем
    extrapolation_frames: int = 5 # кадров для оценки наклона при исправлении отрезка у границы
    label_max_run: int = 6        # самый длинный «одиночный» отрезок струна/лад, который заменяется
    finger_median_win: int = 5    # медиана по координатам кончика пальца


def project(matrix: np.ndarray, points) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.c_[array, np.ones(len(array))] @ np.asarray(matrix, dtype=np.float64).T

    with np.errstate(all="ignore"):
        return homogeneous[:, :2] / homogeneous[:, 2:3]


def load_jsonl(path: Path) -> list[dict]:
    entries = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if line:
                entries.append(json.loads(line))

    entries.sort(key=lambda entry: entry["frame"])

    return entries


# ---------- Geometry ----------

def parse_geometry(geom: dict) -> dict | None:
    if "homography" not in geom or "track_rect" not in geom:
        return None

    if geom.get("homography_inv") is not None:
        rect_to_image = np.array(geom["homography_inv"], dtype=np.float64)
    else:
        try:
            rect_to_image = np.linalg.inv(np.array(geom["homography"], dtype=np.float64))
        except np.linalg.LinAlgError:
            return None

    track_rect = np.array(geom["track_rect"], dtype=np.float64)

    return {
        "rect_to_image": rect_to_image,
        "tracking": geom.get("tracking") or {},
        "track_rect": track_rect,
        "points": project(rect_to_image, track_rect),
        "bounds": np.array(geom["fret_bounds"], dtype=np.float64),
        "h": float(geom["rect_size"][1]),
        "string_margin": float(geom.get("string_margin", 0.05)),
    }


def rolling_reference(points: np.ndarray, window: int) -> np.ndarray:
    """Опорная траектория: медиана соседних кадров, сдвинутых вдоль робастной локальной скорости
    (плавное движение гитары не считается выбросом, в том числе у границ ряда)."""
    half = window // 2
    count = len(points)
    reference = np.empty_like(points)
    differences = np.diff(points, axis=0)

    for t in range(count):
        low, high = max(0, t - half), min(count, t + half + 1)
        slope = np.median(differences[low:high - 1], axis=0) if high - low >= 3 else np.zeros(points.shape[1:])
        offsets = (t - np.arange(low, high))[:, None, None]
        reference[t] = np.median(points[low:high] + slope[None] * offsets, axis=0)

    return reference


def repair_outlier_segments(points: np.ndarray, cfg: SmoothingConfig) -> tuple[np.ndarray, dict]:
    """points: (N, 4, 2) — опорные точки грифа по обновлениям геометрии.

    Находит короткие отрезки, сильно отличающиеся от соседей, и заменяет их линейной
    интерполяцией между соседними нормальными кадрами. Отрезки, у которых соседи слева и
    справа сами сильно расходятся (реальный скачок камеры), и длинные отрезки не трогаются.
    """
    n = len(points)
    fixed = points.copy()
    info = {"threshold_px": None, "segments_found": 0, "segments_repaired": [], "segments_kept": []}

    if n < 5:
        return fixed, info

    reference = rolling_reference(points, cfg.window)
    deviation = np.linalg.norm(points - reference, axis=2).max(axis=1)
    threshold = max(cfg.min_dev_px, cfg.mad_k * 1.4826 * float(np.median(deviation)))
    bad = deviation > threshold
    info["threshold_px"] = round(float(threshold), 2)

    segments, t = [], 0

    while t < n:
        if not bad[t]:
            t += 1
            continue

        start = t

        while t < n and bad[t]:
            t += 1

        segments.append((start, t - 1))

    info["segments_found"] = len(segments)

    for start, end in segments:
        length = end - start + 1
        left = start - 1 if start > 0 else None
        right = end + 1 if end < n - 1 else None

        if length > cfg.max_segment:
            info["segments_kept"].append({"start": start, "end": end, "reason": "too_long"})
            continue

        if left is not None and right is not None:
            # расхождение соседей за вычетом ожидаемого плавного движения (по опорной траектории)
            disagreement = np.linalg.norm(
                (points[right] - points[left]) - (reference[right] - reference[left]), axis=1
            ).max()

            if disagreement > cfg.jump_factor * threshold:
                info["segments_kept"].append({"start": start, "end": end, "reason": "real_jump"})
                continue

            for i, frame in enumerate(range(start, end + 1)):
                weight = (i + 1) / (length + 1)
                fixed[frame] = points[left] * (1.0 - weight) + points[right] * weight
        elif right is not None:
            k = min(cfg.extrapolation_frames, n - 1 - right)
            slope = (points[right + k] - points[right]) / k if k > 0 else np.zeros((4, 2))

            for frame in range(start, end + 1):
                fixed[frame] = points[right] + slope * (frame - right)
        elif left is not None:
            k = min(cfg.extrapolation_frames, left)
            slope = (points[left] - points[left - k]) / k if k > 0 else np.zeros((4, 2))

            for frame in range(start, end + 1):
                fixed[frame] = points[left] + slope * (frame - left)
        else:
            continue

        info["segments_repaired"].append({"start": start, "end": end, "frames": length})

    return fixed, info


def smooth_geometry(entries: list[dict], cfg: SmoothingConfig) -> tuple[list, dict]:
    """Возвращает геометрию для каждого кадра (None, если её нет) и отчёт."""
    states, refreshed, current = [], [], None

    for index, entry in enumerate(entries):
        geom = entry.get("fretboard")

        if isinstance(geom, dict):
            parsed = parse_geometry(geom)

            if parsed is not None:
                current = parsed
                refreshed.append(index)
        elif entry.get("fretboard_active") is False:
            current = None

        states.append(current)

    report = {"geometry_updates": len(refreshed)}

    if len(refreshed) < 5:
        return states, {**report, "note": "too few geometry updates for smoothing"}

    originals = [states[i] for i in refreshed]
    points = np.stack([state["points"] for state in originals])
    fixed, info = repair_outlier_segments(points, cfg)
    report.update(info)

    replacement = {}

    for original, new_points in zip(originals, fixed):
        if np.abs(new_points - original["points"]).max() < 1e-6:
            continue

        rect_to_image, _ = cv2.findHomography(
            original["track_rect"].astype(np.float64),
            new_points.astype(np.float64),
            0,
        )

        if rect_to_image is None:
            continue

        rect_to_image = rect_to_image / rect_to_image[2, 2]

        replacement[id(original)] = {**original, "rect_to_image": rect_to_image, "points": new_points, "repaired": True}

    states = [replacement.get(id(state), state) if state is not None else None for state in states]
    report["frames_with_corrected_geometry"] = sum(1 for s in states if s is not None and s.get("repaired"))

    return states, report


# ---------- Fingers: recompute string/fret, then repair isolated label runs ----------

def repair_label_runs(labels: list, max_run: int) -> tuple[list, int]:
    """Одиночные короткие отрезки с другим значением между двумя одинаковыми соседями
    заменяются значением соседей (A A A X X A A -> A A A A A A A)."""
    labels, changed = list(labels), 0

    for _ in range(3):
        runs, i = [], 0

        while i < len(labels):
            j = i

            while j + 1 < len(labels) and labels[j + 1] == labels[i]:
                j += 1

            runs.append((i, j, labels[i]))
            i = j + 1

        modified = False

        for k in range(1, len(runs) - 1):
            start, end, label = runs[k]
            before, after = runs[k - 1][2], runs[k + 1][2]

            if ABSENT in (label, before, after):
                continue

            if before == after and label != before and end - start + 1 <= max_run:
                for frame in range(start, end + 1):
                    labels[frame] = before

                changed += end - start + 1
                modified = True

        if not modified:
            break

    return labels, changed


def recompute_fingers(entries, states, cfg: SmoothingConfig, deps) -> tuple[list, dict]:
    ml = deps.settings.ml_pipeline_settings
    names = set()
    raw_labels, history = {}, {}

    for index, entry in enumerate(entries):
        fingers = entry.get("fingers") or []

        if not fingers or states[index] is None or states[index]["tracking"].get("misses"):
            history.clear()

        n_strings = (entry.get("guitar") or {}).get("n_strings") or 6
        strings_map = ml.strings_4 if n_strings == 4 else ml.strings_6
        max_fret = MAX_FRET_BY_CLASS.get((entry.get("guitar") or {}).get("class"), 24)
        state = states[index]
        inverse = np.linalg.inv(state["rect_to_image"]) if state is not None else None
        present = set()

        for finger in fingers:
            name = finger["finger"]
            names.add(name)
            present.add(name)
            raw_labels.setdefault(name, [ABSENT] * len(entries))

            queue = history.setdefault(name, deque(maxlen=cfg.finger_median_win))
            if state is None or state["tracking"].get("misses") or finger.get("geometry_rejection"):
                queue.clear()
                continue

            queue.append(project(inverse, [finger["global_xy"]])[0])
            uv = np.median(np.array(queue), axis=0)
            finger["rect_xy"] = [round(float(uv[0]), 1), round(float(uv[1]), 1)]
            location = deps.locate_on_fretboard(
                uv,
                {"h": state["h"], "bounds": state["bounds"], "string_margin": state["string_margin"]},
                n_strings,
                strings_map,
            )

            if location and 0 <= location["fret"] <= max_fret:
                margin = state["string_margin"]
                pitch = (1 - 2 * margin) / (n_strings - 1)
                if not margin - pitch/2 <= uv[1] / state["h"] <= 1 - margin + pitch/2:
                    continue
                raw_labels[name][index] = (location["string"], location["fret"])
            else:
                raw_labels[name][index] = OFF_BOARD

    changed_total = 0
    repaired_labels = {}

    for name, labels in raw_labels.items():
        repaired_labels[name], changed = repair_label_runs(labels, cfg.label_max_run)
        changed_total += changed

    press_fingers = set(ml.press_fingers)
    presses_per_entry = []

    for index, entry in enumerate(entries):
        presses = set()

        for finger in entry.get("fingers") or []:
            label = repaired_labels[finger["finger"]][index]
            covered = finger.pop("barre_strings", [])
            original = finger.get("string"), finger.get("fret")

            if isinstance(label, tuple):
                finger.update(string=label[0], fret=label[1], on_fretboard=True)
                finger["press_candidate"] = finger["finger"] in press_fingers

                if finger["press_candidate"]:
                    presses.add(label)
                    if covered and original == label and entry.get("barre_enabled"):
                        finger["barre_strings"] = covered
                        presses.update((s, label[1]) for s in covered)
            else:
                finger.update(string=None, fret=None, on_fretboard=False, press_candidate=False)

        entry["press_candidates"] = [{"string": s, "fret": f} for s, f in sorted(presses)]
        presses_per_entry.append(presses)

    return presses_per_entry, {"finger_labels_changed": changed_total}


# ---------- Press events + MIDI ----------

def build_events(entries, presses_per_entry, summary: dict, deps) -> list:
    ml = deps.settings.ml_pipeline_settings
    tracker = deps.PressTracker(ml.min_stable_frames)

    for entry, presses in zip(entries, presses_per_entry):
        t = entry.get("geometry_time", entry["time_sec"])
        if entry.get("contact_reset") or entry.get("scene_cut"):
            tracker.finish(t)
        tracker.update(t, presses)

    if entries:
        tracker.finish(t + 1 / (summary.get("source_fps") or 30.0))

    n_strings = summary.get("n_strings") or 6

    for event in tracker.events:
        for pressed in event["pressed"]:
            midi = ml.tuning[str(n_strings)][str(pressed["string"])] + pressed["fret"]
            pressed["midi_note"] = midi
            pressed["note"] = ml.note_names[midi % 12] + str(midi // 12 - 1)

    return tracker.events


def write_geometry_back(entries, states) -> None:
    for entry, state in zip(entries, states):
        geom = entry.get("fretboard")

        if isinstance(geom, dict) and state is not None and state.get("repaired"):
            geom["homography_inv"] = state["rect_to_image"].tolist()
            geom["homography"] = np.linalg.inv(state["rect_to_image"]).tolist()
            geom["postprocessed"] = True


def run_postprocess(entries: list[dict], summary: dict, cfg: SmoothingConfig, deps):
    # Never smooth a trajectory or a label run across two independent shots.
    cuts = [i for i, entry in enumerate(entries) if i and
            (entry.get("contact_reset") or entry.get("scene_cut"))]
    states, presses = [], []
    reports = []
    changed = 0
    for start, end in zip([0, *cuts], [*cuts, len(entries)]):
        segment = entries[start:end]
        boards, report = smooth_geometry(segment, cfg)
        keys, finger_stats = recompute_fingers(segment, boards, cfg, deps)
        states.extend(boards)
        presses.extend(keys)
        changed += finger_stats["finger_labels_changed"]
        reports.append(report)
    geometry_report = reports[0] if not cuts else {"segments": reports}
    finger_report = {"finger_labels_changed": changed}
    events = build_events(entries, presses, summary, deps)
    write_geometry_back(entries, states)

    new_summary = dict(summary)
    old_events = summary.get("press_events", [])
    new_summary["press_events"] = events
    new_summary["postprocess"] = {
        "geometry": geometry_report,
        **finger_report,
        "press_events_before": len(old_events),
        "press_events_after": len(events),
    }

    return entries, new_summary


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-process pipeline results: repair outlier segments of the fretboard geometry and finger labels."
    )

    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--output_jsonl", type=Path, default=None)
    parser.add_argument("--output_summary", type=Path, default=None)

    defaults = SmoothingConfig()

    for name, value in vars(defaults).items():
        parser.add_argument(f"--{name}", type=type(value), default=value)

    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = SmoothingConfig(**{name: getattr(args, name) for name in vars(SmoothingConfig())})

    from guitarcv_restapi.core import settings
    from guitarcv_restapi.ml import PressTracker
    from guitarcv_restapi.ml.processing.fret import locate_on_fretboard

    deps = SimpleNamespace(settings=settings, PressTracker=PressTracker, locate_on_fretboard=locate_on_fretboard)

    entries = load_jsonl(args.jsonl)
    summary = {}

    if args.summary is not None and args.summary.exists():
        summary = json.loads(args.summary.read_text(encoding="utf-8"))

    entries, new_summary = run_postprocess(entries, summary, cfg, deps)

    output_jsonl = args.output_jsonl or args.jsonl.with_name(args.jsonl.stem + "_smoothed.jsonl")
    output_summary = args.output_summary or (
        args.summary.with_name(args.summary.stem + "_smoothed.json") if args.summary else output_jsonl.with_suffix(".summary.json")
    )

    with output_jsonl.open("w", encoding="utf-8") as file:
        for entry in entries:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")

    output_summary.write_text(json.dumps(new_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(new_summary["postprocess"], ensure_ascii=False, indent=2))
    print(f"JSONL: {output_jsonl}")
    print(f"Summary: {output_summary}")


if __name__ == "__main__":
    main()
