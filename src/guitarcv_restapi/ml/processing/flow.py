"""Short-lived motion estimates relative to the last accepted pose frame."""
import cv2
import numpy as np

from .tracking import project_points


class BoardFlow:
    def __init__(self, interval: int, recovery_frames: int = 0):
        self.interval = interval
        self.recovery_frames = recovery_frames
        self.recover_until = -1
        self.reference = None
        self.points = None
        self.index = 0

    def reset(self, frame, index, board, hand_box=None):
        self.reference = None
        if board is None or board["tracking"]["misses"]:
            return
        # Drawing-time parallelism correction moves endpoints off the image features.
        raw = {n: (a, b) for n, a, b, _ in board.get("inlier_points", [])}
        perspective = board.get("perspective")
        usable = None
        if perspective:
            # Reject supports whose transverse mismatch exceeds 10% of local span.
            usable = {n for n, seen, predicted in zip(
                perspective["numbers"], perspective["measured_px"], perspective["projected_px"]
            ) if abs(seen - predicted) <= .1 * predicted}
        pairs = []
        for wire in board["wires"]:
            number = wire.get("fret_number")
            if wire["fallback"] or (usable is not None and number not in usable):
                continue
            pairs.append(raw.get(number, (wire["top"], wire["bottom"])))
        if len(pairs) < 5:
            return
        self.hand_box = hand_box
        self.points = np.asarray(pairs, dtype=np.float32).reshape(-1, 2)
        self.reference = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.index = index

    def estimate(self, frame, index, hand_box=None):
        if self.reference is None:
            return None
        # Moving fingers can uncover previously hidden wires even on a stationary neck.
        changed = (self.hand_box is None) != (hand_box is None)
        if not changed and hand_box is not None:
            x1, y1, x2, y2 = self.hand_box
            changed = np.max(np.abs(np.subtract(hand_box, self.hand_box))) > .04 * min(x2 - x1, y2 - y1)
        if changed:
            self.recover_until = index + self.recovery_frames
            return None
        if index <= self.recover_until or index - self.index >= self.interval:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != self.reference.shape:
            return None
        # Avoid coarse pyramid levels where the LK window spans most of the image.
        levels = max(0, min(3, int(np.log2(min(gray.shape) / 50))))
        before = self.points
        after, ok, error = cv2.calcOpticalFlowPyrLK(self.reference, gray, before, None, maxLevel=levels)
        if after is None:
            return None
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.reference, after, None, maxLevel=levels)
        if back is None:
            return None
        valid = (ok.ravel() & reverse.ravel()).astype(bool)
        valid &= (error.ravel() < 18) & (np.linalg.norm(back - before, axis=1) < 1.0)
        if valid.sum() < max(8, .65 * len(before)):
            return None
        affine, mask = cv2.estimateAffinePartial2D(
            before[valid], after[valid], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if affine is None or not np.isfinite(affine).all():
            return None
        # Require support on both sides and across the length of the neck.
        support = np.flatnonzero(valid)[mask.ravel().astype(bool)]
        if (len(support) < .6 * len(before) or min(np.bincount(support % 2, minlength=2)) < 3
                or np.ptp(support // 2) < .6 * (len(before) // 2 - 1)):
            return None
        scale = np.linalg.norm(affine[:, 0])
        displacement = np.linalg.norm(after[support] - before[support], axis=1)
        if not .98 <= scale <= 1.02 or displacement.max() > 12:
            return None
        return np.vstack((affine, [0., 0., 1.]))


def moved_board(board, motion):
    """Produce a projected view without feeding synthetic measurements into the tracker."""
    if board is None or motion is None:
        return board
    transform = np.asarray(motion, dtype=float)
    result = dict(board)
    result["Hinv"] = transform @ board["Hinv"]
    result["H"] = np.linalg.inv(result["Hinv"])
    tracking = dict(board["tracking"], status="flow")
    for key in ("nut_top", "nut_bottom"):
        tracking[key] = project_points(transform, [tracking[key]])[0].tolist()
    result["tracking"] = tracking
    for key in ("wires", "rejected"):
        result[key] = []
        for wire in board[key]:
            top, bottom = project_points(transform, [wire["top"], wire["bottom"]])
            result[key].append(dict(wire, top=top, bottom=bottom))
    grid = board["full_grid"]
    if grid is not None:
        result["full_grid"] = dict(grid, Hinv=transform @ grid["Hinv"])
    return result
