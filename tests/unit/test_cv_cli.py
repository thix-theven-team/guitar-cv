import json

import cv2
import numpy as np
import pytest

from guitarcv_restapi import cv_test
from guitarcv_restapi.ml.utils import frames_for_duration
from guitarcv_restapi.ml.visualize_pipeline_result import iter_entries


def test_relocated_video_and_existing_summary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "data/videos/sample.mp4"
    video.parent.mkdir(parents=True)
    video.touch()
    original = tmp_path / video.name
    assert cv_test.resolve_video(original.relative_to(tmp_path)) == video
    assert cv_test.resolve_video(original) == video
    unrelated = tmp_path / "other" / video.name
    assert cv_test.resolve_video(unrelated) == unrelated
    original.touch()
    assert cv_test.resolve_video(original) == original


def test_visualization_reads_sparse_records_lazily():
    entries = iter_entries(['{"frame": 0}', ' ', '{"frame": "4"}', '{"frame": 3}'])
    assert next(entries)["frame"] == 0
    assert next(entries)["frame"] == 4
    with pytest.raises(ValueError, match="increasing"):
        next(entries)


def test_automatic_render_stops_after_processed_frames(tmp_path, monkeypatch):
    video = tmp_path / "sample video.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    def infer(source, directory, limit, duration, adaptive_pose, barre):
        assert barre
        assert limit is None and duration == 0.08
        limit = frames_for_duration(duration, 25)
        assert source == video and limit == 2
        rows = [json.dumps({"frame": i, "time_sec": i / 25}) for i in range(limit)]
        (directory / "frames.jsonl").write_text("\n".join(rows))
        (directory / "summary.json").write_text(json.dumps({"video": str(video)}))

    monkeypatch.setattr(cv_test, "infer", infer)
    monkeypatch.chdir(tmp_path)
    cv_test.main([str(video), "-n", "0.08", "--barre", "--snapshot-every", "1"])
    directory, = (tmp_path / "outputs" / video.stem).iterdir()
    report = json.loads((directory / "fret_check.report.json").read_text())
    assert report["frames"] == 2
    assert len(list((directory / "snapshots").glob("*.png"))) == 2
    monkeypatch.setattr(cv_test, "infer", lambda *args: pytest.fail("Unexpected inference"))
    cv_test.main(["--visualize-only", str(directory)])
    capture = cv2.VideoCapture(str(directory / "fret_check.avi"))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 2
    capture.release()
    (directory / "frames.jsonl").write_text('{"frame": 1}\n{"frame": 3}\n')
    cv_test.main(["--visualize-only", str(directory)])
    report = json.loads((directory / "fret_check.report.json").read_text())
    assert report["frames"] == 4


def test_skip_render_and_failed_run(tmp_path, monkeypatch):
    video = tmp_path / "video.mp4"
    video.touch()
    monkeypatch.setattr(cv_test, "render", lambda *args: pytest.fail("Unexpected render"))
    monkeypatch.setattr(cv_test, "infer", lambda *args: None)
    cv_test.main([str(video), "-o", str(tmp_path), "--no-visualize"])

    def fail(*args):
        raise ValueError("Incomplete video")

    monkeypatch.setattr(cv_test, "infer", fail)
    with pytest.raises(SystemExit) as error:
        cv_test.main([str(video), "-o", str(tmp_path)])
    assert error.value.code == 1


@pytest.mark.parametrize("args", [[], ["-n", "0"], ["-n", "nan"], ["-n", "1", "--max-frames", "2"], ["--no-visualize", "--show"]])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit) as error:
        cv_test.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("duration, fps, expected", [
    (2, 25, 50), (1, 29.97, 30), (0.07, 30, 3), (0.28, 25, 7),
])
def test_duration_limit(duration, fps, expected):
    assert frames_for_duration(duration, fps) == expected
