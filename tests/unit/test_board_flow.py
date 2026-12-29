import cv2
import numpy as np

from guitarcv_restapi.ml.processing.flow import BoardFlow


def scene():
    image = np.random.default_rng(24).integers(0, 256, (240, 400, 3), dtype=np.uint8)
    board = {"tracking": {"misses": 0}, "wires": [
        {"top": [x, 80], "bottom": [x, 160], "fallback": False}
        for x in range(60, 350, 35)
    ]}
    return image, board


def test_flow_tracks_translation_and_expires():
    image, board = scene()
    flow = BoardFlow(3)
    flow.reset(image, 0, board)
    expected = np.array([[1., 0., 3.], [0., 1., 2.]])
    moved = cv2.warpAffine(image, expected, (400, 240))
    np.testing.assert_allclose(flow.estimate(moved, 1)[:2], expected, atol=.1)
    assert flow.estimate(moved, 3) is None
    assert flow.estimate(np.zeros_like(image), 1) is None
    board["tracking"]["misses"] = 1
    flow.reset(image, 4, board)
    assert flow.estimate(image, 5) is None


def test_hand_motion_forces_detection_during_recovery():
    image, board = scene()
    flow = BoardFlow(3, recovery_frames=2)
    flow.reset(image, 0, board, [0, 0, 100, 100])
    hand = [20, 0, 120, 100]
    assert flow.estimate(image, 1, hand) is None
    for i in (2, 3):
        flow.reset(image, i - 1, board, hand)
        assert flow.estimate(image, i, hand) is None
    flow.reset(image, 3, board, hand)
    assert flow.estimate(image, 4, hand) is not None
    assert flow.estimate(image, 5, None) is None


def test_flow_uses_raw_endpoints_and_requires_five_reliable_wires():
    image, board = scene()
    flow = BoardFlow(3)
    board["inlier_points"] = []
    for n, wire in enumerate(board["wires"]):
        wire["fret_number"] = n
        x = wire["top"][0]
        board["inlier_points"].append((n, [x, 82], [x, 162], 1))
    board["perspective"] = dict(numbers=list(range(9)), measured_px=[80] * 9,
                                projected_px=[80] * 5 + [100] * 4)
    flow.reset(image, 0, board)
    assert flow.points.shape == (10, 2)
    np.testing.assert_array_equal(flow.points[:2], [[60, 82], [60, 162]])
    board["wires"][0]["fallback"] = True
    flow.reset(image, 1, board)
    assert flow.estimate(image, 2) is None
