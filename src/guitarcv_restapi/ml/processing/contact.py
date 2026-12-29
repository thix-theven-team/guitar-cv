"""Deterministic contact localization from an existing hand skeleton."""
from collections import deque

import numpy as np

from .fret import locate_on_fretboard, string_positions
from ..utils import median_smooth_point, transform_points


def joint_angles(points, tip: int) -> dict:
    """Internal angles in degrees. A straight joint is 180 degrees."""
    if points is None or tip < 4:
        return {}
    xyz = np.asarray(points[tip - 3:tip + 1], dtype=float)
    bones = np.diff(xyz, axis=0)
    lengths = np.linalg.norm(bones, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-8):
        return {}
    unit = bones / lengths[:, None]
    angles = np.degrees(np.arccos(np.clip(-(unit[:-1] * unit[1:]).sum(axis=1), -1, 1)))
    names = ("mcp_deg", "ip_deg") if tip == 4 else ("pip_deg", "dip_deg")
    return {name: round(float(angle), 2) for name, angle in zip(names, angles)}


def barre_strings(rect, angles, board, fret, rows, strings, tip_string):
    """Conservative visual hypothesis for a straight index covering 3+ strings."""
    if angles.get("pip_deg", 0) < 155 or angles.get("dip_deg", 0) < 155:
        return []
    # Follow the distal and middle phalanges only, without extrapolating
    # the tip to the board edge or assuming contact across the palm.
    chain = rect[[8, 7, 6]]
    if not np.isfinite(chain).all():
        return []
    u, v = chain.T
    left, right = board["bounds"][fret - 1:fret + 1]
    if u.min() < left or u.max() >= right or np.ptp(u) > .45 * (right - left):
        return []
    pitch = rows[1] - rows[0]
    if ((v[1] - v[0]) * (v[2] - v[1]) <= 0 or
            np.ptp(v) < 1.8 * pitch or np.ptp(u) > .36 * np.ptp(v)):
        return []
    covered = [int(string) for y, string in zip(rows, strings)
               if v.min() - .25 * pitch <= y <= v.max() + .25 * pitch]
    return covered if len(covered) >= 3 and tip_string in covered else []


class FingerContacts:
    """Filter in the moving board frame and resolve borderline string changes."""

    def __init__(self, config, strings, max_fret, *, barre=False):
        self.barre = barre
        self.strings = strings
        self.max_fret = max_fret
        self.config = config
        self.history = {name: deque(maxlen=config.smooth_win) for name in config.fingertips}
        self.previous = {}

    def reset(self):
        self.previous.clear()
        for history in self.history.values():
            history.clear()

    def locate(self, points, world, geometry, board):
        """Return observations for diagnostics plus eligible string/fret pairs."""
        fingers, presses = [], set()
        if board is None or board["tracking"]["misses"]:
            self.reset()
            rect = None
        else:
            rect = transform_points(board["H"], points)
            rows = string_positions(board["h"], len(self.strings), board["string_margin"])
            pitch = rows[1] - rows[0]
        for name, tip in self.config.fingertips.items():
            record = dict(finger=name, landmark_id=tip, global_xy=[round(v, 1) for v in points[tip]],
                          rect_xy=None, string=None, fret=None, on_fretboard=False,
                          press_candidate=False, angles=joint_angles(world, tip))
            fingers.append(record)
            if rect is None:
                record["geometry_rejection"] = "stale_geometry" if board else "no_geometry"
                continue
            previous = self.previous.pop(name, None)
            pair = rect[[tip, tip - 1]]
            if not np.isfinite(pair).all():
                self.history[name].clear()
                record["geometry_rejection"] = "invalid_projection"
                continue
            xy, dip = median_smooth_point(self.history[name], pair)
            record["rect_xy"] = [round(float(v), 2) for v in xy]
            location = locate_on_fretboard(xy, board, len(self.strings), self.strings)
            if not location or location["fret"] > self.max_fret:
                continue
            fret = location["fret"]
            string = location["string"]
            distances = np.abs(rows - xy[1]) / pitch
            nearest = int(np.argmin(distances))
            # The pad may extend towards DIP. Only use it for hysteresis at a
            # boundary, never to create a new contact on a distant string.
            pad_v = xy[1] + .2 * (dip[1] - xy[1])
            pad_row = int(np.argmin(np.abs(rows - pad_v)))
            if (previous == self.strings[pad_row] and distances[pad_row] <= .6
                    and distances[nearest] <= .5):
                string = previous
            record.update(string=string, fret=fret, on_fretboard=True,
                          string_distance=round(float(distances[self.strings.index(string)]), 3),
                          pad_ambiguous=pad_row != nearest)
            reason = geometry.rejection(board, fret)
            if reason is None and distances[nearest] > .5:
                reason = "too_far_from_string"
            record["geometry_rejection"] = reason
            if reason is None and name in self.config.press_fingers:
                self.previous[name] = string
                record["press_candidate"] = True
                presses.add((string, fret))
                if self.barre and name == "index" and tip == 8:
                    covered = barre_strings(rect, record["angles"], board, fret, rows,
                                            self.strings, string)
                    if covered:
                        record["barre_strings"] = covered
                        presses.update((s, fret) for s in covered)
        return fingers, presses
