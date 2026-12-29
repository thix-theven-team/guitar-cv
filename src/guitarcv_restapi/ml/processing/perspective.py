"""Transverse scale diagnostics from measured wire endpoints."""
import numpy as np

from .tracking import project_points


def wire_perspective(frets, board, rect_to_image) -> dict | None:
    """Compare measured and projected lengths before drawing-time alignment.

    Group the ends of the visible span to reduce sensitivity to one noisy
    endpoint. Neither the edge of a crop nor the length ratio identifies fret 0.
    """
    observed = sorted((f for f in frets if not f.fallback), key=lambda f: f.fret_number)
    if len(observed) < 4:
        return None
    numbers = [f.fret_number for f in observed]
    lengths = np.array([f.length for f in observed])
    endpoints = [board.rect_points(n) for n in numbers]
    projected = project_points(rect_to_image, endpoints).reshape(-1, 2, 2)
    expected = np.linalg.norm(projected[:, 1] - projected[:, 0], axis=1)
    if not np.isfinite(expected).all() or np.any(expected < 1) or np.any(lengths < 1):
        return None
    group = max(2, len(observed) // 3)

    def ratio(values):
        return float(np.median(values[-group:]) / np.median(values[:group]))

    errors = np.abs(lengths / expected - 1.)
    return {
        "numbers": numbers,
        "measured_px": lengths.round(2).tolist(),
        "projected_px": expected.round(2).tolist(),
        "length_ratio": round(ratio(lengths), 5),
        "projected_ratio": round(ratio(expected), 5),
        "median_relative_error": round(float(np.median(errors)), 5),
        "p90_relative_error": round(float(np.percentile(errors, 90)), 5),
    }
