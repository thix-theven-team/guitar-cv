from collections import deque

import numpy as np

from guitarcv_restapi.ml.utils.utils import median_smooth_point


def test_median_smooth_point_rejects_an_isolated_landmark_spike() -> None:
    history = deque(maxlen=5)

    median_smooth_point(history, (10, 10))
    median_smooth_point(history, (11, 10))
    stable = median_smooth_point(history, (100, 100))

    assert np.allclose(stable, (11, 10))
    assert len(history) == 3
