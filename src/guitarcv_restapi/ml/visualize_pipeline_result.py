from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np


COLOR_DETECTED = (0, 255, 0)
COLOR_TRUSTED = (255, 200, 0)
COLOR_UNCERTAIN = (140, 140, 140)
COLOR_STRING = (0, 200, 255)
COLOR_TEXT = (255, 255, 255)
FINGER_COLOR = (0, 0, 255)
PRESS_COLOR = (0, 255, 255)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay final frets (with numbers) and strings from frames.jsonl on the source video."
    )

    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--jsonl", type=Path, required=True, help="frames.jsonl produced by MLPipeline.run")
    parser.add_argument("--output", type=Path, default=Path("outputs/fret_check.avi"))
    parser.add_argument("--report", type=Path, default=None, help="Stats JSON path (default: <output>.report.json)")

    parser.add_argument("--n_strings", type=int, default=None, help="Override number of strings")
    parser.add_argument("--string_margin", type=float, default=0.05)
    parser.add_argument("--max_fret", type=int, default=24)
    parser.add_argument("--extend", type=int, default=2, help="Model frets drawn beyond the detected range")
    parser.add_argument("--all_frets", action="store_true", help="Draw every model fret 0..max_fret")
    parser.add_argument("--grid_max", type=int, default=21, help="Last fret of the full grid")
    parser.add_argument("--no_full_grid", action="store_true", help="Ignore the accumulated full grid")
    parser.add_argument("--no_fingers", action="store_true")
    parser.add_argument("--stop-at-last-entry", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--snapshot_dir", type=Path, default=None)
    parser.add_argument("--snapshot_every", type=int, default=0, help="Save a PNG every N frames")

    return parser.parse_args(argv)


def project(matrix: np.ndarray, points) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.c_[array, np.ones(len(array))] @ np.asarray(matrix, dtype=np.float64).T

    with np.errstate(all="ignore"):
        return homogeneous[:, :2] / homogeneous[:, 2:3]


def iter_entries(lines: Iterable[str]) -> Iterator[dict]:
    """Read the pipeline's chronological JSONL without retaining hand and pose history."""
    previous = -1
    for line in lines:
        if not line.strip():
            continue
        entry = json.loads(line)
        index = int(entry["frame"])
        if index <= previous:
            raise ValueError(f"Expected increasing frame numbers, got {index} after {previous}")
        entry["frame"] = index
        previous = index
        yield entry


def parse_fretboard(geom, default_margin: float) -> dict | None:
    if not isinstance(geom, dict) or "homography" not in geom:
        return None

    if geom.get("homography_inv") is not None:
        rect_to_image = np.array(geom["homography_inv"], dtype=np.float64)
    else:
        try:
            rect_to_image = np.linalg.inv(np.array(geom["homography"], dtype=np.float64))
        except np.linalg.LinAlgError:
            return None

    bounds = np.array(geom["fret_bounds"], dtype=np.float64)
    detected = {
        int(w["fret_number"])
        for w in geom.get("wires", [])
        if w.get("fret_number") is not None
    }

    grid = None
    full_grid = geom.get("full_grid")

    if isinstance(full_grid, dict) and full_grid.get("homography_inv") is not None:
        grid = {
            "rect_to_image": np.array(full_grid["homography_inv"], dtype=np.float64),
            "sigma": np.array(full_grid.get("sigma_px", []), dtype=np.float64),
            "usable": int(full_grid.get("usable", len(bounds) - 1)),
            "trusted_max": int(full_grid.get("trusted_max", -1)),
            "trusted_mask": full_grid.get("trusted_mask"),
        }

    return {
        "rect_to_image": rect_to_image,
        "bounds": bounds,
        "h": float(geom["rect_size"][1]),
        "detected": detected,
        "margin": float(geom.get("string_margin", default_margin)),
        "quality": geom.get("quality", {}),
        "perspective": geom.get("perspective"),
        "misses": (geom.get("tracking") or {}).get("misses", 0),
        "n_wires": int(geom.get("n_wires", len(detected))),
        "n_rejected": int(geom.get("n_rejected", 0)),
        "rejected_reasons": geom.get("rejected_reasons", {}),
        "grid": grid,
    }


def extended_bounds(bounds: np.ndarray, last: int) -> np.ndarray:
    """Положения ладов 0..last в rect-единицах (по первому ладу восстанавливается мензура)."""
    if len(bounds) > last:
        return bounds[: last + 1]

    scale_length = bounds[1] / (1.0 - 2.0 ** (-1.0 / 12.0))

    return scale_length * (1.0 - 2.0 ** (-np.arange(0, last + 1) / 12.0))


def build_overlay(state: dict, n_strings: int, args: argparse.Namespace) -> dict:
    h, margin = state["h"], state["margin"]
    detected = state["detected"]
    grid = None if args.no_full_grid else state["grid"]

    if grid is not None:
        last = min(args.grid_max, grid["usable"])
        bounds = extended_bounds(state["bounds"], last)
        matrix, first = grid["rect_to_image"], 0
    else:
        bounds = state["bounds"]
        matrix = state["rect_to_image"]
        max_fret = min(args.max_fret, len(bounds) - 1)

        if args.all_frets or not detected:
            first, last = 0, max_fret
        else:
            first = max(0, min(detected) - args.extend)
            last = min(max_fret, max(detected) + args.extend)

    frets = []

    for number in range(first, last + 1):
        top, bottom = project(matrix, [(bounds[number], 0.0), (bounds[number], h)])

        if number in detected:
            tier = "detected"
        elif grid is not None and grid.get("trusted_mask") is not None:
            mask = grid["trusted_mask"]
            tier = "trusted" if number < len(mask) and mask[number] else "uncertain"
        elif grid is None or number <= grid["trusted_max"]:
            tier = "trusted"
        else:
            tier = "uncertain"

        frets.append({"number": number, "top": top, "bottom": bottom, "tier": tier})

    v_positions = h * np.linspace(margin, 1.0 - margin, n_strings) if n_strings > 1 else np.array([h / 2])
    strings = []

    for index, v in enumerate(v_positions, start=1):
        start, end = project(matrix, [(bounds[first], v), (bounds[last], v)])
        strings.append({"index": index, "start": start, "end": end})

    return {"frets": frets, "strings": strings, "first": first, "last": last, "full_grid": grid is not None}


def clip_segment(a, b, width: int, height: int):
    limit = 1e6
    p1 = tuple(int(round(float(np.clip(v, -limit, limit)))) for v in a)
    p2 = tuple(int(round(float(np.clip(v, -limit, limit)))) for v in b)
    inside, q1, q2 = cv2.clipLine((0, 0, width, height), p1, p2)

    return (q1, q2) if inside else None


def put_label(image, text, origin, color, scale=0.5):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(origin[0]), int(origin[1])
    cv2.rectangle(image, (x - 2, y - h - 3), (x + w + 2, y + 3), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_overlay(image: np.ndarray, overlay: dict) -> None:
    height, width = image.shape[:2]
    colors = {"detected": COLOR_DETECTED, "trusted": COLOR_TRUSTED, "uncertain": COLOR_UNCERTAIN}

    for string in overlay["strings"]:
        segment = clip_segment(string["start"], string["end"], width, height)

        if segment is None:
            continue

        cv2.line(image, segment[0], segment[1], COLOR_STRING, 1, cv2.LINE_AA)
        put_label(image, str(string["index"]), (segment[0][0] + 4, segment[0][1] - 4), COLOR_STRING, 0.4)

    for fret in overlay["frets"]:
        segment = clip_segment(fret["top"], fret["bottom"], width, height)

        if segment is None:
            continue

        color = colors[fret["tier"]]
        cv2.line(image, segment[0], segment[1], color, 2 if fret["tier"] == "detected" else 1, cv2.LINE_AA)
        label = "nut" if fret["number"] == 0 else str(fret["number"])

        if fret["tier"] == "uncertain":
            label += "?"

        put_label(image, label, (segment[0][0] - 8, max(14, segment[0][1] - 6)), color)


def draw_fingers(image: np.ndarray, entry: dict) -> None:
    for finger in entry.get("fingers", []):
        x, y = finger["global_xy"]
        color = PRESS_COLOR if finger.get("press_candidate") else FINGER_COLOR
        covered = finger.get("barre_strings")
        landmarks = entry.get("landmarks_xy")
        if covered and landmarks and len(landmarks) > 8:
            chain = np.rint(landmarks[6:9]).astype(np.int32)
            cv2.polylines(image, [chain], False, color, 3, cv2.LINE_AA)
        cv2.circle(image, (int(x), int(y)), 5, color, -1)

        if finger.get("string") is not None:
            strings = f"barre? s{covered[0]}-{covered[-1]}" if covered else f"s{finger['string']}"
            put_label(image, f"{strings}f{finger['fret']}", (int(x) + 6, int(y) - 6), color, 0.45)


def draw_hud(image: np.ndarray, frame_idx: int, entry: dict | None, state: dict | None, n_strings: int) -> None:
    if state is None:
        lines = [f"frame {frame_idx} | fretboard: NONE"]
    else:
        quality = state["quality"]
        grid = state["grid"]
        grid_text = f" | max trusted {grid['trusted_max']}" if grid is not None else ""
        lines = [
            f"frame {frame_idx} | strings {n_strings} | wires {state['n_wires']} | "
            f"rejected {state['n_rejected']} | err {quality.get('mean_error_px', float('nan')):.1f}px{grid_text}",
        ]

        profile = state.get("perspective")
        if state.get("misses"):
            lines.append("Stale board | contact detection suspended")
        elif profile:
            lines.append(f"Wire length ratio {profile['length_ratio']:.2f} | "
                         f"median mismatch {profile['median_relative_error']:.1%}")

    if entry is not None and entry.get("press_candidates"):
        pressed = ", ".join(f"s{p['string']}f{p['fret']}" for p in entry["press_candidates"])
        lines.append(f"press: {pressed}")

    for i, text in enumerate(lines):
        put_label(image, text, (10, 24 + 22 * i), COLOR_TEXT, 0.55)


class Stats:
    def __init__(self):
        self.frames = 0
        self.frames_with_board = 0
        self.frames_with_grid = 0
        self.refreshes = 0
        self.length_errors = []
        self.length_ratios = []
        self.errors = []
        self.n_wires = []
        self.trusted = []
        self.rejected = Counter()
        self.ranges = Counter()
        self.shifts = []
        self._previous_corners = None

    def frame(self, state: dict | None) -> None:
        self.frames += 1
        self.frames_with_board += int(state is not None)
        self.frames_with_grid += int(state is not None and state["grid"] is not None)

    def refresh(self, state: dict) -> None:
        self.refreshes += 1
        if state.get("perspective"):
            self.length_errors.append(100 * state["perspective"]["median_relative_error"])
            self.length_ratios.append(state["perspective"]["length_ratio"])
        self.n_wires.append(state["n_wires"])

        if "mean_error_px" in state["quality"]:
            self.errors.append(float(state["quality"]["mean_error_px"]))

        if state["grid"] is not None:
            self.trusted.append(state["grid"]["trusted_max"])

        self.rejected.update(state["rejected_reasons"])

        if state["detected"]:
            self.ranges[(min(state["detected"]), max(state["detected"]))] += 1

        bounds, h = state["bounds"], state["h"]
        last = min(12, len(bounds) - 1)
        reference = [(bounds[1], 0.0), (bounds[last], 0.0), (bounds[last], h), (bounds[1], h)]
        corners = project(state["rect_to_image"], reference)

        if self._previous_corners is not None:
            self.shifts.append(float(np.linalg.norm(corners - self._previous_corners, axis=1).mean()))

        self._previous_corners = corners

    def report(self) -> dict:
        def stat(values):
            if not values:
                return None

            array = np.asarray(values, dtype=float)
            return {
                "mean": round(float(array.mean()), 2),
                "median": round(float(np.median(array)), 2),
                "p95": round(float(np.percentile(array, 95)), 2),
                "max": round(float(array.max()), 2),
            }

        return {
            "frames": self.frames,
            "frames_with_fretboard_pct": round(100.0 * self.frames_with_board / max(self.frames, 1), 1),
            "frames_with_full_grid_pct": round(100.0 * self.frames_with_grid / max(self.frames, 1), 1),
            "geometry_refreshes": self.refreshes,
            "wire_length_ratio": stat(self.length_ratios),
            "median_wire_length_error_pct": stat(self.length_errors),
            "mean_reprojection_error_px": stat(self.errors),
            "wires_per_refresh": stat(self.n_wires),
            "trusted_max_fret": stat(self.trusted),
            "homography_jitter_px_between_refreshes": stat(self.shifts),
            "rejected_reasons": dict(self.rejected),
            "most_common_fret_ranges": [
                {"first": a, "last": b, "refreshes": c} for (a, b), c in self.ranges.most_common(5)
            ],
        }


def save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)

    if success:
        encoded.tofile(str(path))


def main(argv=None) -> None:
    args = parse_args(argv)
    with args.jsonl.open(encoding="utf-8") as stream:
        render(args, iter_entries(stream))


def render(args: argparse.Namespace, entries: Iterator[dict]) -> None:
    pending = next(entries, None)
    if pending is None:
        raise ValueError(f"No processed frames in {args.jsonl}")
    capture = cv2.VideoCapture(str(args.video))

    if not capture.isOpened():
        raise ValueError(f"Could not open video: {args.video}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))

    if not writer.isOpened():
        capture.release()
        raise OSError(f"Cannot write video: {args.output}")
    stats = Stats()
    state, n_strings, frame_idx = None, args.n_strings or 6, 0

    try:
        while pending is not None or not args.stop_at_last_entry:
            success, frame = capture.read()

            if not success:
                break

            entry = pending if pending is not None and pending["frame"] == frame_idx else None

            if entry is not None:
                pending = next(entries, None)
                guitar_strings = (entry.get("guitar") or {}).get("n_strings")
                n_strings = args.n_strings or guitar_strings or n_strings

                geom = entry.get("fretboard")

                if isinstance(geom, dict):
                    state = parse_fretboard(geom, args.string_margin)

                    if state is not None and not state["misses"] and entry.get("geometry_motion") is None:
                        stats.refresh(state)
                elif entry.get("fretboard_active") is False:
                    state = None

            if state is not None:
                draw_overlay(frame, build_overlay(state, n_strings, args))

            if entry is not None and not args.no_fingers:
                draw_fingers(frame, entry)

            draw_hud(frame, frame_idx, entry, state, n_strings)
            stats.frame(state)

            writer.write(frame)

            if args.snapshot_dir is not None and args.snapshot_every > 0 and frame_idx % args.snapshot_every == 0:
                save_png(args.snapshot_dir / f"frame_{frame_idx:06d}.png", frame)

            if args.show:
                cv2.imshow("Fret check", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
    finally:
        capture.release()
        writer.release()
        cv2.destroyAllWindows()

    report = stats.report()
    report_path = args.report or args.output.with_suffix(".report.json")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Video: {args.output}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
