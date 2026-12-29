"""Detect large, spatially distributed visual discontinuities without inference."""
import cv2
import numpy as np


class SceneChange:
    def __init__(self):
        self.previous = None

    def update(self, frame) -> bool:
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        current = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        previous, self.previous = self.previous, current
        if previous is None:
            return False
        # Ignore uniform exposure shifts and local changes near the hand.
        a = current - current.mean()
        b = previous - previous.mean()
        delta = np.abs(a - b).reshape(4, 9, 8, 8).mean(axis=(1, 3))
        if np.count_nonzero(delta > 24) < 20:
            return False
        return bool(float((a * b).sum()) < .45 * np.linalg.norm(a) * np.linalg.norm(b))
