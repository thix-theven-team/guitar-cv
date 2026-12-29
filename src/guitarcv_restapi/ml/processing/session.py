"""Shared frame-level geometry for inference and offline replay."""
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from .fret import get_fret_config, wires_to_frets
from .fret_geometry import FretboardTracker, build_fretboard_model, project_points


@dataclass(frozen=True)
class BoardBoundary:
    """Full-frame pixel coordinates. A crop edge must never be labelled as a nut."""
    polygon: list[list[float]] | None = None
    nut: list[list[float]] | None = None

    def __post_init__(self):
        if self.polygon is not None:
            contour = np.asarray(self.polygon, np.float32)
            if (contour.shape != (4, 2) or not np.isfinite(contour).all()
                    or not cv2.isContourConvex(contour)):
                raise ValueError("Expected four ordered convex board corners")
        if self.nut is not None:
            nut = np.asarray(self.nut, float)
            if nut.shape != (2, 2) or not np.isfinite(nut).all() or np.linalg.norm(nut[0]-nut[1]) < 1:
                raise ValueError("Expected two distinct nut endpoints")


def observation(wires, boundary=None):
    """Serialize before geometry filtering. None means skipped, [] means missed."""
    if wires is None:
        return None
    return {
        "wires": [
            {k: np.asarray(v).tolist() for k, v in wire.items() if k != "mid"}
            for wire in wires
        ],
        "boundary": None if boundary is None else {
            k: np.asarray(v).tolist() for k, v in asdict(boundary).items() if v is not None
        },
    }


class GeometrySession:
    def __init__(self, cfg=None):
        self.cfg = cfg or get_fret_config()
        self.tracker = FretboardTracker(self.cfg)

    def step(self, t, wires=None, boundary=None):
        tracker = self.tracker
        tracker.expire(t)
        if wires is None:
            return tracker.fb
        frets = wires_to_frets(wires)
        if boundary is not None and boundary.polygon is not None:
            contour = np.asarray(boundary.polygon, np.float32)
            frets = [f for f in frets if cv2.pointPolygonTest(
                contour, tuple(map(float, f.center)), False) >= 0]
        external = boundary is not None and boundary.nut is not None and self.cfg.nut_lock
        hint = np.asarray(boundary.nut) if external else tracker.predict_nut(t)
        # An independent anchor allows zero even if the first wire usually means fret 1.
        anchored = external or (tracker.fb and tracker.fb["numbering"] != "relative")
        cfg = replace(self.cfg, first_is_nut=True) if anchored else self.cfg
        model = build_fretboard_model(frets, cfg, hint, tracker.prior)
        if model is not None and external:
            if model["diagnostics"]["nut_lock"] != "locked":
                model = None
            else:
                model["external_anchor"] = True
        return tracker.update(model, t)

    def rejection(self, fb, fret):
        if fb["tracking"]["misses"]:
            return "stale_geometry"
        if self.cfg.require_anchor and fb["numbering"] == "relative":
            return "unanchored"
        edges = {fret - 1, fret}
        observed = {w["fret_number"] for w in fb["wires"] if not w["fallback"]}
        missing = edges - observed
        if not missing:
            return None
        grid = fb["full_grid"]
        if grid is None:
            # The initial model may start at fret 1 without a visible nut.
            lo, hi = fb["fret_numbers"][0], fb["fret_numbers"][-1]
            return None if max(1, lo) <= fret <= hi else "extrapolated"
        mask = grid["trusted_mask"]
        if any(k >= len(mask) or not mask[k] for k in missing):
            return "uncertain_bounds"
        # A stable pooled grid can still lag behind the current projection.
        points = [(fb["bounds"][k], fb["h"] / 2) for k in missing]
        delta = project_points(grid["Hinv"], points) - project_points(fb["Hinv"], points)
        if np.max(np.linalg.norm(delta, axis=1)) > self.cfg.full_grid_sigma_px:
            return "grid_disagreement"
        return None
