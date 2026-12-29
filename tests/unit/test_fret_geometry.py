import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from guitarcv_restapi.ml.processing.fret import extract_fret_wires
from guitarcv_restapi.ml.processing.fret_geometry import BoardModel, Fret, FretGeometryConfig, project_points
from guitarcv_restapi.ml.processing.perspective import wire_perspective
from guitarcv_restapi.ml.processing.session import BoardBoundary, GeometrySession, observation
from guitarcv_restapi.ml.replay import replay


def session(**kwargs):
    return GeometrySession(FretGeometryConfig(first_is_nut=True, rect_h=240, max_hypotheses=40, **kwargs))


def wires(start=0):
    board = BoardModel(3250, 240)
    result = []
    for i in range(start, 12):
        x = 1500 - board.position(i) * .4
        result.append(dict(top=np.array([x, 200]), bottom=np.array([x, 296]), conf=.99))
    return result


nut = BoardBoundary(nut=[[1500, 200], [1500, 296]])


def test_horizontal_wire_has_distinct_endpoints():
    result = MagicMock()
    result.boxes.__len__.return_value = 1
    result.boxes.conf = [.9]
    result.keypoints.conf = None
    result.keypoints.xy.cpu().numpy.return_value = np.array([[[82., 42], [10, 42]]])
    wire, = extract_fret_wires(result, .25, .2)
    np.testing.assert_array_equal(wire["top"], [10, 42])
    np.testing.assert_array_equal(wire["bottom"], [82, 42])
    assert not wire["fallback"]


def test_wire_length_profile_uses_measured_endpoints_only():
    board = BoardModel(3250, 240)
    matrix = np.array([[-.4, 0, 1500], [0, .4, 200], [.00015, 0, 1.]])
    observed = []
    for number in range(5):
        a, b = project_points(matrix, board.rect_points(number))
        observed.append(Fret(a, b, fret_number=number, fallback=number == 2))
    assert wire_perspective(observed[:4], board, matrix) is None
    profile = wire_perspective(observed[::-1], board, matrix)
    assert profile["numbers"] == [0, 1, 3, 4]
    assert profile["median_relative_error"] == 0
    assert profile["length_ratio"] == profile["projected_ratio"] < 1.
    observed[-1].right_point[1] += 20
    assert wire_perspective(observed, board, matrix)["p90_relative_error"] > .1


def test_hidden_nut_and_late_anchor():
    g = session(require_anchor=True)
    fb = g.step(0, wires(3))
    assert fb["quality"]["mean_error_px"] < .001
    assert g.rejection(fb, 4) == "unanchored"
    fb = g.step(.04, wires(3), nut)
    assert fb["tracking"]["status"] == "reanchored"
    assert fb["fret_numbers"] == list(range(3, 12))
    assert g.rejection(fb, 4) is None
    fb = g.step(.08, wires(3))
    assert fb["numbering"] == "tracked"
    assert fb["fret_numbers"][0] == 3


def test_missing_detections_and_skipped_frames():
    g = session(max_age_s=.2)
    assert g.step(0, wires(), nut)["numbering"] == "anchored"
    assert g.step(.04, [])["tracking"]["misses"] == 1
    assert g.step(.1)["tracking"]["misses"] == 1
    assert g.step(.21) is None
    assert g.step(.25, wires(3))["numbering"] == "relative"


def test_polygon_is_not_a_nut():
    region = BoardBoundary(polygon=[[800, 150], [1490, 150], [1490, 310], [800, 310]])
    fb = session().step(0, wires(), region)
    assert fb["numbering"] == "relative"
    assert fb["diagnostics"]["detections"] == 11
    with pytest.raises(ValueError):
        BoardBoundary(polygon=[[1, 1]] * 4)


def test_both_fret_edges_must_be_trusted():
    g = session()
    fb = g.step(0, wires())
    fb["full_grid"]["trusted_mask"][3] = False
    assert g.rejection(fb, 3) is None  # direct observations take priority
    fb["wires"] = [w for w in fb["wires"] if w["fret_number"] != 3]
    assert g.rejection(fb, 3) == g.rejection(fb, 4) == "uncertain_bounds"
    assert g.rejection(fb, 5) is None


def test_replay_with_duplicates_and_missing_fret():
    data = wires()
    data.pop(6)
    data.append(data[2])
    fb = session().step(0, data, nut)
    assert fb["fret_numbers"] == [i for i in range(12) if i != 6]
    row = dict(frame=0, geometry_time=0, geometry_input=observation(data, nut),
               fretboard_active=True, fretboard={"homography_inv": fb["Hinv"].tolist()})
    assert replay([json.loads(json.dumps(row))], session()) == {"frames": 1, "anchored": 1}


def test_anchor_overrides_first_wire_convention():
    g = GeometrySession(FretGeometryConfig(first_is_nut=False, rect_h=240, max_hypotheses=40))
    assert g.step(0, wires(), nut)["fret_numbers"][0] == 0
    assert g.step(.04, wires())["numbering"] == "tracked"


def test_replay_label_and_strict_mode():
    from guitarcv_restapi.core import settings

    g = session(require_anchor=True)
    row = dict(frame=0, geometry_time=0, geometry_input=observation(wires()),
               fretboard_active=True, fretboard=None, guitar={"n_strings": 6})
    labels = {"0": {"contacts": [dict(xy=[1465, 205], fret=1,
                                      string=settings.ml_pipeline_settings.strings_6[0])]}}
    assert replay([row], g, labels).get("accepted", 0) == 0
    labels["0"]["boundary"] = {"nut": nut.nut}
    assert replay([row], session(require_anchor=True), labels)["correct"] == 1


def test_replay_barre_override_and_candidate_metrics():
    from guitarcv_restapi.core import settings

    points = np.zeros((21, 2))
    points[5:9] = [[1465, 330], [1465, 291], [1465, 248], [1465, 205]]
    row = dict(frame=0, geometry_time=0, geometry_input=observation(wires(), nut),
               fretboard_active=True, fretboard=None, guitar={"n_strings": 6, "class": "Acoustic_guitar"},
               landmarks_xy=points.tolist(), world_landmarks=np.column_stack((points, np.zeros(21))).tolist(),
               barre_enabled=True, press_candidates=[dict(string=s, fret=1) for s in range(1, 7)])
    truth = [dict(string=s, fret=1) for s in settings.ml_pipeline_settings.strings_6[:3]]
    labels = {"0": {"pressed": truth}}
    report = replay([row], session(), labels)
    assert report["changed_candidate_frames"] == 0
    assert report["barre_candidate_frames"] == 1
    assert report["candidate_precision"] == .5
    assert report["candidate_recall"] == 1
    assert report["candidate_f1"] == pytest.approx(2 / 3)
    disabled = replay([row], session(), labels, barre=False)
    assert disabled["changed_candidate_frames"] == 1
    assert disabled["candidate_tp"] == 1 and disabled["candidate_fn"] == 2
    assert "candidate_f1" not in replay([row], session())
    no_hand = dict(row, landmarks_xy=None, press_candidates=[])
    empty = replay([no_hand], session(), {"0": {"pressed": []}})
    assert empty["labelled_press_frames"] == 1 and empty["candidate_f1"] is None


@pytest.mark.parametrize("factor", [.8, 1, 2])
def test_perspective_with_noise(factor):
    rng = np.random.default_rng(1)
    data = wires()
    for w in data:
        for key in ("top", "bottom"):
            x, y = w[key]
            w[key] = factor * np.array([x, y + .12*x]) / (1 + .00008*x) + rng.normal(0, .3, 2)
    fb = session().step(0, data)
    assert fb["fret_numbers"] == list(range(12))


def test_unbeatable_prior_skips_search_but_preserves_geometry():
    g = session(prior_bonus=0.1)
    first = g.step(0, wires())
    second = g.step(.04, wires())
    assert first["diagnostics"]["hypotheses_tried"] > 0
    assert second["diagnostics"]["hypotheses_tried"] == 0
    assert first["fret_numbers"] == second["fret_numbers"]
    np.testing.assert_allclose(first["Hinv"], second["Hinv"], atol=1e-4)


def test_tied_prior_still_checks_alternative_hypotheses():
    g = session(prior_bonus=0)
    g.step(0, wires())
    assert g.step(.04, wires())["diagnostics"]["hypotheses_tried"] > 0


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_score_pruning_preserves_winner_on_noisy_wires(monkeypatch, seed):
    from guitarcv_restapi.ml.processing import fret_geometry

    rng = np.random.default_rng(seed)
    data = wires()
    for wire in data:
        for key in ("top", "bottom"):
            wire[key] = wire[key] + rng.normal(0, 2, 2)
    optimized = session().step(0, data)
    monkeypatch.setattr(fret_geometry, "score_bounds",
                        lambda batch, *args: (np.full(len(batch), np.inf), np.zeros(len(batch))))
    exhaustive = session().step(0, data)
    assert optimized["diagnostics"]["hypotheses_pruned"] > 0
    assert optimized["fret_numbers"] == exhaustive["fret_numbers"]
    np.testing.assert_allclose(optimized["Hinv"], exhaustive["Hinv"], atol=1e-8)


def test_flow_projection_does_not_mutate_detector_history():
    from guitarcv_restapi.ml.processing.flow import moved_board

    g = session()
    board = g.step(0, wires(), nut)
    motion = np.array([[1., 0., 3.], [0., 1., -2.], [0., 0., 1.]])
    moved = moved_board(board, motion)
    assert g.step(.05) is board
    assert board["tracking"]["status"] == "init"
    assert moved["tracking"]["status"] == "flow"
    np.testing.assert_allclose(moved["H"] @ moved["Hinv"], np.eye(3), atol=1e-8)
    np.testing.assert_allclose(moved["full_grid"]["Hinv"], motion @ board["full_grid"]["Hinv"])
    np.testing.assert_allclose(moved["wires"][0]["top"] - board["wires"][0]["top"], [3, -2])
    rows = [
        dict(frame=0, geometry_time=0, geometry_input=observation(wires(), nut),
             fretboard_active=True, fretboard={"homography_inv": board["Hinv"].tolist()}),
        dict(frame=1, geometry_time=.05, geometry_input=None, geometry_motion=motion.tolist(),
             fretboard_active=True, fretboard={"homography_inv": moved["Hinv"].tolist()}),
    ]
    assert replay(rows, session()) == {"frames": 2, "anchored": 2}
    assert g.step(.6) is None


def test_temporal_pool_compensates_for_rotation():
    import cv2
    from guitarcv_restapi.ml.processing.fret_geometry import project_points

    g = session()
    for i in range(31):
        affine = cv2.getRotationMatrix2D((1150, 248), i / 3, 1)
        data = wires()
        for wire in data:
            for key in ("top", "bottom"):
                wire[key] = affine @ np.r_[wire[key], 1.]
        fb = g.step(i / 30, data)
    grid = fb["full_grid"]
    centers = [[fb["bounds"][n], 120.] for n in range(12)]
    expected = [(wire["top"] + wire["bottom"]) / 2 for wire in data]
    np.testing.assert_allclose(project_points(grid["Hinv"], centers), expected, atol=.01)
