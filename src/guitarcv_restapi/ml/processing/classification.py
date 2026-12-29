from collections import Counter
from dataclasses import dataclass

import cv2

from guitarcv_restapi.core import settings


def classify_guitar(models, frame, conf_thr):
    """Поддерживает и classify-модель (probs), и detect-модель (boxes)."""
    imgsz = 224 if models.model_guitar.task == "classify" else 640
    r = models.model_guitar.predict(frame, imgsz=imgsz, device=settings.ml_pipeline_settings.device, verbose=False)[0]

    if r.probs is not None:                              # classification
        conf = float(r.probs.top1conf)
        if conf >= conf_thr:
            return r.names[int(r.probs.top1)], round(conf, 3), None
        return None, 0.0, None

    if r.boxes is not None and len(r.boxes):             # detection
        i = int(r.boxes.conf.argmax())
        conf = float(r.boxes.conf[i])
        if conf >= conf_thr:
            bbox = [round(float(v), 1) for v in r.boxes.xyxy[i].tolist()]
            return r.names[int(r.boxes.cls[i])], round(conf, 3), bbox

    return None, 0.0, None


def n_strings_for_class(name):
    s = (name or "").lower()
    return 4 if ("bass" in s or "бас" in s) else 6


@dataclass(frozen=True)
class VideoClassification:
    name: str | None
    confidence: float
    votes: dict[str, float]
    samples: list[dict]
    boxes: dict[int, list[float]]


def sample_indices(fps: float, length: int | None, count: int, period: float) -> list[int]:
    """Compress the sampling interval for short clips without repeating frames."""
    if length is not None:
        count = min(count, length)
    step = max(1.0, fps * period)
    if length is not None and count > 1:
        step = min(step, (length - 1) / (count - 1))
    return [round(i * step) for i in range(count)]


def classify_video(models, video: str, fps: float, length: int | None, cfg) -> VideoClassification:
    """Read a bounded prefix separately so the main decoder always starts at zero."""
    indices = sample_indices(fps, length, cfg.cls_max_samples, cfg.cls_period_sec)
    samples = []
    votes = Counter()
    capture = cv2.VideoCapture(video)
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video for classification: {video}")
        position = 0
        for index in indices:
            while position < index and capture.grab():
                position += 1
            if position != index:
                break
            ok, frame = capture.read()
            if not ok:
                break
            position += 1
            name, confidence, bbox = classify_guitar(models, frame, cfg.cls_conf)
            samples.append({"frame": index, "time_sec": round(index / fps, 6),
                            "class": name, "confidence": confidence, "bbox": bbox})
            if name:
                votes[name] += confidence
    finally:
        capture.release()

    if not votes:
        return VideoClassification(None, 0.0, {}, samples, {})
    # Counter preserves first occurrence for equal totals.
    winner, score = votes.most_common(1)[0]
    boxes = {s["frame"]: s["bbox"] for s in samples if s["class"] == winner and s["bbox"]}
    confidence = round(score / len(samples), 3)
    return VideoClassification(winner, confidence, dict(votes), samples, boxes)
