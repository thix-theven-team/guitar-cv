"""Replay saved pose observations and evaluate labelled contacts without inference."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from guitarcv_restapi.core import settings
from .processing.contact import FingerContacts
from .processing.flow import moved_board
from .processing.fret import locate_on_fretboard
from .processing.fret_geometry import FretGeometryConfig, project_points
from .processing.session import BoardBoundary, GeometrySession


def replay(rows, session, labels=None, *, barre: bool | None = None):
    counts = Counter()
    ml = settings.ml_pipeline_settings
    pending = dict(labels or {})
    contacts = None
    for row in rows:
        frame = str(row["frame"])
        annotation = pending.pop(frame, {})
        if row.get("scene_cut"):
            session.tracker.reset()
        obs = row["geometry_input"]
        if obs is None:
            if "boundary" in annotation:
                raise ValueError(f"Frame {frame} has no pose refresh")
            fb = moved_board(session.step(row["geometry_time"]), row.get("geometry_motion"))
        else:
            boundary = annotation.get("boundary", obs["boundary"])
            fb = session.step(row["geometry_time"], obs["wires"],
                              BoardBoundary(**boundary) if boundary else None)
        counts["frames"] += 1
        counts[fb["numbering"] if fb else "lost"] += 1
        if "landmarks_xy" not in row and ("pressed" in annotation or barre is not None):
            raise ValueError(f"Frame {frame} lacks recorded hand observations")
        if "landmarks_xy" in row:
            n = row["guitar"]["n_strings"]
            strings = ml.strings_4 if n == 4 else ml.strings_6
            maximum = 20 if row["guitar"]["class"] == "Acoustic_guitar" else 24
            enabled = row.get("barre_enabled", False) if barre is None else barre
            if (contacts is None or contacts.strings != strings or
                    contacts.max_fret != maximum or contacts.barre != enabled):
                contacts = FingerContacts(ml, strings, maximum, barre=enabled)
            if row.get("scene_cut") or (obs is not None and fb is not None and
                    fb["tracking"]["status"] in ("init", "reacquired", "reanchored")):
                contacts.reset()
            if row["landmarks_xy"]:
                fingers, keys = contacts.locate(row["landmarks_xy"], row.get("world_landmarks"), session, fb)
                if any(f.get("barre_strings") for f in fingers):
                    counts["barre_candidate_frames"] += 1
            else:
                contacts.reset()
                keys = set()
            saved = {(k["string"], k["fret"]) for k in row["press_candidates"]}
            counts["contact_frames_checked"] += 1
            counts["changed_candidate_frames"] += int(keys != saved)
            # Only complete frame labels allow counting false positives.
            if "pressed" in annotation:
                truth = {(p["string"], p["fret"]) for p in annotation["pressed"]}
                counts["labelled_press_frames"] += 1
                counts["candidate_tp"] += len(keys & truth)
                counts["candidate_fp"] += len(keys - truth)
                counts["candidate_fn"] += len(truth - keys)
        reference = row["fretboard"]
        if isinstance(reference, dict) and fb is not None:
            if not np.allclose(fb["Hinv"], reference["homography_inv"], atol=1e-6):
                counts["changed_homographies"] += 1
        if (fb is not None) != row["fretboard_active"]:
            counts["changed_availability"] += 1
        if fb is not None:
            for finger in row.get("fingers", []):
                if finger["on_fretboard"]:
                    counts["saved_positions"] += 1
                    counts["accepted_saved_positions"] += int(
                        session.rejection(fb, finger["fret"]) is None)
        for point in annotation.get("contacts", []):
            counts["labelled"] += 1
            if fb is None:
                continue
            n = row["guitar"]["n_strings"]
            strings = ml.strings_4 if n == 4 else ml.strings_6
            uv = project_points(fb["H"], [point["xy"]])[0]
            loc = locate_on_fretboard(uv, fb, n, strings)
            if loc and session.rejection(fb, loc["fret"]) is None:
                counts["accepted"] += 1
                counts["correct"] += int(all(loc[k] == point[k] for k in ("string", "fret")))
    if pending:
        raise ValueError(f"Unknown annotated frames: {list(pending)}")
    result = dict(counts)
    if counts["labelled_press_frames"]:
        tp, fp, fn = (counts[f"candidate_{key}"] for key in ("tp", "fp", "fn"))
        result["candidate_precision"] = tp / (tp + fp) if tp + fp else None
        result["candidate_recall"] = tp / (tp + fn) if tp + fn else None
        result["candidate_f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--barre", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the stored barre setting for all frames")
    args = parser.parse_args()
    cfg = None
    if args.summary:
        cfg = FretGeometryConfig(**json.loads(args.summary.read_text())["config"]["geometry"])
    labels = json.loads(args.labels.read_text()) if args.labels else {}
    with args.frames.open() as stream:
        print(json.dumps(replay(map(json.loads, stream), GeometrySession(cfg), labels,
                                barre=args.barre), indent=2))


if __name__ == "__main__":
    main()
