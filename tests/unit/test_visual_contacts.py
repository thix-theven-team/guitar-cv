from dataclasses import replace

import numpy as np

from guitarcv_restapi.core import settings
from guitarcv_restapi.ml.processing.contact import FingerContacts, joint_angles
from guitarcv_restapi.ml.processing.scene import SceneChange
from guitarcv_restapi.ml.processing.session import GeometrySession


def board(offset=0):
    return dict(H=np.array([[1., 0, -offset], [0, 1., 0], [0, 0, 1.]]),
                tracking={"misses": 0}, numbering="anchored", bounds=[0, 100, 200],
                h=100., string_margin=.05, wires=[dict(fret_number=i, fallback=False)
                                                 for i in range(3)])


def skeleton(x, tip, dip):
    points = np.zeros((21, 2))
    points[8] = x, tip
    points[7] = x, dip
    return points.tolist()


def contacts(window=1, *, barre=False):
    cfg = replace(settings.ml_pipeline_settings, smooth_win=window, fingertips={"index": 8})
    return FingerContacts(cfg, [6, 5, 4, 3, 2, 1], 24, barre=barre)


def test_barre_requires_opt_in_straight_index_and_current_geometry():
    g = GeometrySession()
    points = np.zeros((21, 2))
    points[5:9] = [[50, 130], [50, 95], [50, 50], [50, 5]]
    world = np.column_stack((points, np.zeros(21)))
    tip_only = {(6, 1)}
    assert contacts().locate(points, world, g, board())[1] == tip_only
    c = contacts(barre=True)
    records, keys = c.locate(points, world, g, board())
    assert records[0]["barre_strings"] == [6, 5, 4, 3, 2, 1]
    assert keys == {(s, 1) for s in range(1, 7)}
    assert c.locate(points, None, g, board())[1] == tip_only
    stale = board()
    stale["tracking"]["misses"] = 1
    assert not c.locate(points, world, g, stale)[1]
    world[7, 2] = 50
    assert c.locate(points, world, g, board())[1] == tip_only


def test_partial_barre_excludes_adjacent_frets_and_short_or_folded_projections():
    g = GeometrySession()
    c = contacts(barre=True)
    points = np.zeros((21, 2))
    points[5:9] = [[98, 65], [98, 41], [98, 23], [98, 5]]
    world = np.column_stack((points, np.zeros(21)))
    assert c.locate(points, world, g, board())[1] == {(6, 1), (5, 1), (4, 1)}
    for pip in ([101, 41], [98, 25], [98, 15]):
        points[6] = pip
        assert c.locate(points, world, g, board())[1] == {(6, 1)}


def test_contact_hysteresis_uses_distal_segment_only_near_string_boundary():
    c = contacts()
    g = GeometrySession()
    assert c.locate(skeleton(30, 5, 5), None, g, board())[1] == {(6, 1)}
    records, keys = c.locate(skeleton(30, 15, 5), None, g, board())
    assert records[0]["pad_ambiguous"]
    assert keys == {(6, 1)}
    assert c.locate(skeleton(30, 18, -10), None, g, board())[1] == {(5, 1)}
    records, keys = c.locate(skeleton(30, -9, 5), None, g, board())
    assert records[0]["geometry_rejection"] == "too_far_from_string"
    assert not keys


def test_hand_is_smoothed_in_moving_board_coordinates_and_misses_are_ignored():
    c = contacts(3)
    g = GeometrySession()
    for offset in (0, 80, 160):
        _, keys = c.locate(skeleton(offset + 120, 5, 5), None, g, board(offset))
        assert keys == {(6, 2)}
    stale = board()
    stale["tracking"]["misses"] = 1
    assert not c.locate(skeleton(120, 5, 5), None, g, stale)[1]
    assert g.rejection(stale, 2) == "stale_geometry"
    assert c.locate(skeleton(30, 5, 5), None, g, board())[1] == {(6, 1)}


def test_joint_angles_handle_missing_and_degenerate_points():
    xyz = np.zeros((21, 3))
    assert joint_angles(None, 8) == joint_angles(xyz, 8) == {}
    xyz[5:9] = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 0, 1]]
    assert joint_angles(xyz, 8) == {"pip_deg": 180., "dip_deg": 90.}


def test_scene_cut_ignores_local_change_and_uniform_brightness():
    scenes = SceneChange()
    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    frame[:, :64] = 180
    assert not scenes.update(frame)
    assert not scenes.update(frame + 15)
    frame[:10, :10] = 0
    assert not scenes.update(frame)
    assert scenes.update(255 - frame) is True


def test_scene_flags_are_json_serializable_after_large_contrast_changes():
    import json

    scenes = SceneChange()
    frame = np.zeros((36, 64, 3), dtype=np.uint8)
    frame[:, :32] = 240
    flags = [scenes.update(image) for image in (frame, frame // 2, 255 - frame)]
    assert json.dumps(flags) == "[false, false, true]"
