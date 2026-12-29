"""Run inference and render a local video without starting the API."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

from guitarcv_restapi.core.config import settings


def resolve_video(path: Path) -> Path:
    """Prefer the supplied path, then try a video moved from the project root."""
    if not path.is_file() and path.parent.resolve() == Path.cwd():
        moved = Path("data/videos") / path.name
        if moved.is_file():
            return moved.resolve()
    return path.resolve()


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive frame count")
    return number


def seconds(value: str) -> float:
    duration = float(value)
    if not math.isfinite(duration) or duration <= 0:
        raise argparse.ArgumentTypeError("Expected a positive duration in seconds")
    return duration


def progress(done: int, total: int) -> None:
    if done == 1 or done % 30 == 0 or done == total:
        print(f"Processed {done}/{total or '?'} frames", flush=True)


def infer(video: Path, directory: Path, limit: int | None, duration: float | None,
          adaptive_pose: int | None = None, barre: bool = False) -> None:
    weights = [settings.models_dir / f"{name}_model.pt" for name in ("hand", "pose", "guitar")]
    for path in weights:
        if not path.is_file():
            raise FileNotFoundError(f"Missing model: {path}")

    from guitarcv_restapi.ml.models import ModelStore
    from guitarcv_restapi.ml.pipeline import MLPipeline

    pipeline = MLPipeline(ModelStore(*map(str, weights)), settings.mediapipe_model_path)
    pipeline.run(
        video_path=video,
        output_video=directory / "annotated.avi",
        frames_jsonl=directory / "frames.jsonl",
        summary_json=directory / "summary.json",
        max_frames=limit,
        max_seconds=duration,
        adaptive_pose=adaptive_pose,
        barre=barre,
        progress=progress,
    )


def render(video: Path, directory: Path, options: list[str]) -> None:
    from guitarcv_restapi.ml.visualize_pipeline_result import main as visualize

    visualize(["--video", str(video), "--jsonl", str(directory / "frames.jsonl"),
               "--output", str(directory / "fret_check.avi"), "--stop-at-last-entry",
               *options])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path, help="Input video")
    parser.add_argument("-o", "--output-dir", type=Path, help="Use a specific results directory")
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("-n", "--max-seconds", type=seconds, metavar="SECONDS",
                       help="Process the first N seconds, e.g. 2.5")
    limit.add_argument("--max-frames", type=positive, help="Process only the first N frames")
    parser.add_argument("--adaptive-pose", type=positive, metavar="N",
                        help="Track motion between pose detections at most N frames apart")
    parser.add_argument("--barre", action="store_true",
                        help="Enable experimental multi-string index finger contacts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-visualize", action="store_true", help="Skip the final rendering pass")
    mode.add_argument("--visualize-only", type=Path, metavar="RUN_DIR",
                      help="Render an existing run without loading models")
    parser.add_argument("--show", action="store_true", help="Preview the final render")
    parser.add_argument("--snapshot-every", type=positive, metavar="N", help="Save a PNG every N frames")
    args = parser.parse_args(argv)
    if args.no_visualize and (args.show or args.snapshot_every):
        parser.error("Preview and snapshots require visualization")
    if args.visualize_only and (args.output_dir or args.max_frames or args.max_seconds or args.adaptive_pose or args.barre):
        parser.error("--visualize-only uses the saved run and cannot change inference options")

    try:
        video = args.video
        directory = args.visualize_only or args.output_dir
        if args.visualize_only and video is None:
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            video = Path(summary["video"])
        if video is not None:
            video = resolve_video(video)
        if video is None or not video.is_file():
            parser.error(f"Provide an existing input video (received {video})")
        if directory is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            directory = Path("outputs") / video.stem / stamp
        directory = directory.resolve()
        if video in (directory / "annotated.avi", directory / "fret_check.avi"):
            parser.error("Choose a different directory to avoid overwriting the input video")
        print(f"Results: {directory}", flush=True)
        if not args.visualize_only:
            directory.mkdir(parents=True, exist_ok=True)
            print("Running inference...", flush=True)
            infer(video, directory, args.max_frames, args.max_seconds, args.adaptive_pose, args.barre)
        if not args.no_visualize:
            options = ["--show"] if args.show else []
            if args.snapshot_every:
                options.extend(["--snapshot_every", str(args.snapshot_every),
                                "--snapshot_dir", str(directory / "snapshots")])
            print("Rendering fretboard...", flush=True)
            render(video, directory, options)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"ML run failed: {exc}\n")


if __name__ == "__main__":
    main()
