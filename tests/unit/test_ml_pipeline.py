import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import guitarcv_restapi.ml as ml
from guitarcv_restapi.ml import pipeline


@pytest.mark.parametrize("confidence, expected, strings", [
    (0.99, "Bass_guitar", 4),
    (0.01, None, 6),
])
def test_fixed_verdict_even_without_frame_count(
    tmp_path, monkeypatch, confidence, expected, strings
):
    cfg = replace(pipeline.settings.ml_pipeline_settings, cls_conf=.5, pose_stride=2, cls_period_sec=0, cls_max_samples=3)
    monkeypatch.setattr(pipeline, "settings", replace(
        pipeline.settings, create_debug_artifacts=False, ml_pipeline_settings=cfg
    ))
    capture = Mock()
    capture.get.side_effect = lambda key: {
        cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 64,
        cv2.CAP_PROP_FPS: 25,
    }.get(key, 0)
    preview = Mock()
    monkeypatch.setattr(cv2, "VideoCapture", Mock(side_effect=[capture, preview] * 2))
    writer = Mock()
    monkeypatch.setattr(cv2, "VideoWriter", writer)
    fingers = Mock()
    monkeypatch.setitem(vars(ml), "MediaPipeFingers", fingers)
    models = Mock()
    models.model_guitar.task = "classify"
    models.model_guitar.predict.side_effect = [
        [SimpleNamespace(probs=SimpleNamespace(top1conf=confidence, top1=i),
                         names={0: "Acoustic_guitar", 1: "Bass_guitar"})]
        for i in [0, 1, 1] * 2
    ]
    models.model_hand.predict.return_value = [SimpleNamespace(boxes=None)]
    models.model_pose.predict.return_value = [SimpleNamespace(boxes=None, keypoints=None)]
    runner = pipeline.MLPipeline(models, tmp_path / "hand.task")
    for run in range(2):
        capture.read.side_effect = [
            (True, np.full((64, 64, 3), i, dtype=np.uint8)) for i in range(5)
        ] + [(False, None)]
        preview.read.side_effect = [
            (True, np.full((64, 64, 3), i, dtype=np.uint8)) for i in range(3)
        ]
        frames, summary = tmp_path / "frames.jsonl", tmp_path / "summary.json"
        runner.run(tmp_path / "input.mp4", tmp_path / "debug.avi", frames, summary)
        assert models.model_guitar.predict.call_count == 3 * (run + 1)
        assert [c.args[0].max() for c in models.model_guitar.predict.call_args_list[-3:]] == [0, 1, 2]
        assert models.model_pose.predict.call_count == 3 * (run + 1)
        result = json.loads(summary.read_text())
        assert result["guitar_class_final"] == expected
        assert len(result["guitar_timeline"]) == 3
        assert result["frames_processed"] == 5
        assert result["n_strings"] == strings
        for row in map(json.loads, frames.read_text().splitlines()):
            assert row["guitar"]["n_strings"] == strings
            assert row["guitar"]["class"] == expected
    assert preview.release.call_count == 2
    writer.assert_not_called()
    assert capture.release.call_count == fingers.return_value.close.call_count == 2


@pytest.mark.parametrize("length, expected", [
    (1, [0]), (3, [0, 1, 2]), (7, [0, 2, 3, 4, 6]),
    (None, [0, 3, 6, 9, 12]),
])
def test_classification_samples_do_not_repeat_or_exceed_limit(length, expected):
    from guitarcv_restapi.ml.processing.classification import sample_indices

    assert sample_indices(30, length, 5, .1) == expected


def test_weighted_vote_uses_only_matching_boxes_and_releases_decoder(monkeypatch):
    from guitarcv_restapi.ml.processing import classification

    capture = Mock()
    capture.read.return_value = (True, object())
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)
    predictions = Mock(side_effect=[
        ("Acoustic_guitar", .3, [1, 1, 3, 3]),
        ("Bass_guitar", .9, [2, 2, 4, 4]),
        ("Acoustic_guitar", .4, [3, 3, 5, 5]),
    ])
    monkeypatch.setattr(classification, "classify_guitar", predictions)
    cfg = SimpleNamespace(cls_max_samples=3, cls_period_sec=.1, cls_conf=.25)
    result = classification.classify_video(None, "clip", 30, 20, cfg)
    assert result.name == "Bass_guitar"
    assert result.boxes == {3: [2, 2, 4, 4]}
    assert result.confidence == .3
    assert capture.grab.call_count == 4
    capture.release.assert_called_once()
