from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from guitarcv_restapi.core import settings
from guitarcv_restapi.ml import PressTracker
from guitarcv_restapi.ml.processing.classification import classify_video, n_strings_for_class
from guitarcv_restapi.ml.processing.contact import FingerContacts
from guitarcv_restapi.ml.processing.fret import extract_fret_wires, string_positions
from guitarcv_restapi.ml.processing.scene import SceneChange
from guitarcv_restapi.ml.processing.flow import BoardFlow, moved_board
from guitarcv_restapi.ml.processing.session import GeometrySession, observation
from guitarcv_restapi.ml.utils import (
    expand_bbox, frames_for_duration, put_ascii, transform_points,
)

if TYPE_CHECKING:
    from guitarcv_restapi.ml.models import ModelStore


logger = logging.getLogger(__name__)

class MLPipeline:
    model_store: ModelStore
    mediapipe_model_path: str | Path

    def __init__(
        self,
        model_store: ModelStore,
        mediapipe_model_path: str | Path = "hand_landmarker.task",
    ):
        self.model_store = model_store
        self.mediapipe_model_path = mediapipe_model_path

    def run(
        self,
        video_path: str | Path,
        output_video: str | Path = "output.avi",
        frames_jsonl: str | Path = "frames.jsonl",
        summary_json: str | Path = "summary.json",
        boundary_provider=None,
        max_frames: int | None = None,
        progress: Callable[[int, int], None] | None = None,
        max_seconds: float | None = None,
        adaptive_pose: int | None = None,
        barre: bool = False,
    ):
        from guitarcv_restapi.ml import MediaPipeFingers

        timings = defaultdict(float)
        ml = settings.ml_pipeline_settings
        debug_video = settings.create_debug_artifacts
        show = debug_video and ml.show_windows
        show_crop = show and ml.show_crop_window

        video_path_str = str(video_path)
        output_video_str = str(output_video)
        frames_jsonl_path = Path(frames_jsonl)
        summary_json_path = Path(summary_json)

        if debug_video:
            Path(output_video_str).parent.mkdir(parents=True, exist_ok=True)
        frames_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)

        mediapipe_path = Path(self.mediapipe_model_path)
        mediapipe_path.parent.mkdir(parents=True, exist_ok=True)

        with ExitStack() as resources:
            cap = cv2.VideoCapture(video_path_str)
            resources.callback(cap.release)
            if not cap.isOpened():
                logger.error(f"Could not open video at path {video_path_str}.")
                raise ValueError(f"Could not open video at path {video_path_str}.")

            logger.info(f"Processing video at path {video_path_str}.")

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if max_seconds is not None:
                limit = frames_for_duration(max_seconds, fps)
                max_frames = limit if max_frames is None else min(limit, max_frames)
            if max_frames is not None and total > 0:
                total = min(total, max_frames)
            out = None
            if debug_video:
                out = cv2.VideoWriter(output_video_str, cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
                resources.callback(out.release)
                if not out.isOpened():
                    raise OSError(f"Could not create debug video: {output_video_str}")

            if show:
                cv2.namedWindow("Pipeline", cv2.WINDOW_NORMAL)
                resources.callback(cv2.destroyAllWindows)
                cv2.resizeWindow("Pipeline", 1280, 720)

            finger_tracker = MediaPipeFingers(model_path=str(mediapipe_path))

            resources.callback(finger_tracker.close)
            tracker = PressTracker(ml.min_stable_frames)

            # Робастная модель грифа + временное сглаживание/кэш гомографии
            geometry = GeometrySession()
            # Observe the new hand position through smoothing and press confirmation.
            recovery = ml.smooth_win + ml.min_stable_frames - 1
            flow = BoardFlow(adaptive_pose, recovery) if adaptive_pose else None
            pose_calls = flow_frames = 0
            hypotheses_tried = hypotheses_pruned = 0

            scenes = SceneChange()
            scene_cuts = []

            frame_idx, t0 = 0, time.perf_counter()
            length = total if total > 0 else max_frames
            verdict = classify_video(self.model_store, video_path_str, fps, length, ml)
            timings["guitar_cls"] = time.perf_counter() - t0
            guitar_name, guitar_conf = verdict.name, verdict.confidence
            n_strings = n_strings_for_class(guitar_name)
            strings_map = ml.strings_4 if n_strings == 4 else ml.strings_6
            max_fret = 20 if guitar_name == "Acoustic_guitar" else 24
            contacts = FingerContacts(ml, strings_map, max_fret, barre=barre)
            barre_frames = 0
            fjson = resources.enter_context(frames_jsonl_path.open("w", encoding="utf-8"))

            while max_frames is None or frame_idx < max_frames:
                measure = time.perf_counter()

                ret, frame = cap.read()
                if not ret:
                    break
                t = frame_idx / fps
                cut = scenes.update(frame)
                if cut:
                    scene_cuts.append(frame_idx)
                    geometry.tracker.reset()
                    if flow is not None:
                        flow = BoardFlow(adaptive_pose, recovery)
                annotated = frame.copy() if debug_video else None

                timings["frame_reading"] += time.perf_counter() - measure

                guitar_bbox = verdict.boxes.get(frame_idx)
                if debug_video and guitar_bbox:
                    x1, y1, x2, y2 = map(int, guitar_bbox)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # --- 2) РУКА: YOLO каждый кадр ---
                measure = time.perf_counter()

                rh = self.model_store.model_hand.predict(
                    frame,
                    imgsz=ml.hand_imgsz,
                    conf=ml.hand_conf,
                    device=ml.device, verbose=False
                )[0]

                timings["hand_predict"] += time.perf_counter() - measure

                measure = time.perf_counter()

                hand_box, hand_conf = None, 0.0
                if rh.boxes is not None and len(rh.boxes):
                    i = int(rh.boxes.conf.argmax())

                    hand_box = [float(v) for v in rh.boxes.xyxy[i].tolist()]
                    hand_conf = float(rh.boxes.conf[i])
                    if debug_video:
                        x1, y1, x2, y2 = map(int, hand_box)

                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
                        put_ascii(annotated, f"hand {hand_conf:.2f}", (x1, max(15, y1 - 8)), color=(0, 255, 255))

                timings["hand_geometry"] += time.perf_counter() - measure

                motion = None
                if flow is not None:
                    measure = time.perf_counter()
                    geometry.tracker.expire(t)
                    if geometry.tracker.fb is not None:
                        motion = flow.estimate(frame, frame_idx, hand_box)
                    pose_refreshed = motion is None
                    timings["optical_flow"] += time.perf_counter() - measure
                else:
                    pose_refreshed = cut or frame_idx % ml.pose_stride == 0

                raw_wires = boundary = None
                if pose_refreshed:
                    measure = time.perf_counter()

                    pose_calls += 1
                    rp = self.model_store.model_pose.predict(frame,
                        imgsz=ml.pose_imgsz,
                        conf=ml.pose_conf,
                        device=ml.device,
                        verbose=False
                    )[0]

                    timings["pose_predict"] += time.perf_counter() - measure

                    measure = time.perf_counter()

                    raw_wires = extract_fret_wires(
                        rp,
                        ml.pose_conf,
                        ml.kp_conf
                    )

                    timings["pose_extract_sort"] += time.perf_counter() - measure

                    measure = time.perf_counter()

                    if boundary_provider is not None:
                        boundary = boundary_provider(frame, frame_idx)
                else:
                    measure = time.perf_counter()

                fb = geometry.step(t, raw_wires, boundary)
                if motion is not None:
                    fb = moved_board(fb, motion)
                    flow_frames += 1
                elif flow is not None:
                    flow.reset(frame, frame_idx, fb, hand_box)
                timings["pose_geometry"] += time.perf_counter() - measure
                wires = fb["wires"] if fb is not None else []

                # --- 4) ПАЛЬЦЫ: MediaPipe на кропе руки -> глобальные координаты -> (струна, лад) ---
                measure = time.perf_counter()
                fingers, presses, crop_vis = [], set(), None
                landmarks_xy = landmarks_z = world = handedness = crop_box = None
                reset_contact = cut or (pose_refreshed and fb is not None and
                                         fb["tracking"]["status"] in ("init", "reacquired", "reanchored"))
                if reset_contact:
                    tracker.finish(t)
                    contacts.reset()

                if hand_box is not None:
                    bx1, by1, bx2, by2 = expand_bbox(hand_box, ml.hand_pad, width, height)
                    crop = frame[by1:by2, bx1:bx2]
                    if crop.size and crop.shape[0] >= 40 and crop.shape[1] >= 40:
                        lms, crop_vis = finger_tracker.process(crop, int(t * 1000), draw=show_crop)
                        if lms is not None:
                            ch, cw = crop.shape[:2]
                            crop_box = [bx1, by1, bx2, by2]
                            landmarks_xy = [[float(bx1 + lm.x * cw), float(by1 + lm.y * ch)] for lm in lms]
                            landmarks_z = [float(lm.z) for lm in lms]
                            world, handedness = finger_tracker.world, finger_tracker.handedness
                            fingers, presses = contacts.locate(landmarks_xy, world, geometry, fb)
                            for rec in fingers:
                                lm = lms[rec["landmark_id"]]
                                rec["crop_norm"] = [round(lm.x, 4), round(lm.y, 4)]
                                if debug_video:
                                    gx, gy = map(int, rec["global_xy"])
                                    color = ml.finger_colors[rec["finger"]]
                                    label = f"s{rec['string']}f{rec['fret']}" if rec["string"] else rec["finger"]
                                    cv2.circle(annotated, (gx, gy), 5, color, -1)
                                    put_ascii(annotated, label, (gx + 6, gy - 6), 0.5, color)
                                    if crop_vis is not None:
                                        put_ascii(crop_vis, label, (int(lm.x * cw) + 4, int(lm.y * ch) - 4), 0.45, color)
                if landmarks_xy is None:
                    contacts.reset()

                barre_frames += int(any(f.get("barre_strings") for f in fingers))
                timings["fingers"] += time.perf_counter() - measure
                measure = time.perf_counter()
                tracker.update(t, presses)
                timings["tracker_update"] += time.perf_counter() - measure

                # --- 5) ОТРИСОВКА ГРИФА ---
                measure = time.perf_counter()

                if debug_video:
                    if fb is not None:
                        for w in fb["rejected"]:                      # отбракованные линии — красным
                            cv2.line(annotated, tuple(w["top"].astype(int)), tuple(w["bottom"].astype(int)), (0, 0, 255), 1)

                    for w in wires:
                        p1, p2 = tuple(w["top"].astype(int)), tuple(w["bottom"].astype(int))
                        color = (0, 165, 255) if w["fallback"] else (255, 200, 0)
                        cv2.line(annotated, p1, p2, color, 2)
                        num = "nut" if w["fret_number"] == 0 else str(w["fret_number"])
                        put_ascii(annotated, num, (p1[0] - 6, max(12, p1[1] - 8)), 0.45, color)

                    if fb is not None:
                        # струны — от string_margin до 1-string_margin ширины грифа, через обратную гомографию
                        for v in string_positions(fb["h"], n_strings, fb["string_margin"]):
                            a, b = transform_points(fb["Hinv"], [(fb["bounds"][0], v), (fb["w"], v)])
                            cv2.line(annotated, tuple(a.astype(int)), tuple(b.astype(int)), (170, 170, 170), 1)

                        if not geometry.cfg.first_is_nut:                 # оценённый порожек
                            a, b = transform_points(fb["Hinv"], [(fb["bounds"][0], 0), (fb["bounds"][0], fb["h"])])
                            cv2.line(annotated, tuple(a.astype(int)), tuple(b.astype(int)), (0, 255, 255), 1)
                            put_ascii(annotated, "nut~", (int(a[0]) - 10, max(12, int(a[1]) - 8)), 0.45, (0, 255, 255))

                    banner = f"Guitar: {guitar_name or '...'} {guitar_conf:.2f} | strings={n_strings} | t={t:.2f}s"
                    cv2.rectangle(annotated, (5, 5), (10 + 8 * len(banner), 32), (0, 0, 0), -1)
                    put_ascii(annotated, banner, (10, 26), 0.6, (255, 255, 255))

                timings["frame_annotating"] += time.perf_counter() - measure

                # --- 6) ПОТОКОВЫЙ JSONL ---
                measure = time.perf_counter()

                geom = "cached"

                if (pose_refreshed or motion is not None) and fb is not None:
                    grid = fb.get("full_grid")

                    measured = pose_refreshed and not fb["tracking"]["misses"]
                    if measured:
                        hypotheses_tried += fb["diagnostics"]["hypotheses_tried"]
                        hypotheses_pruned += fb["diagnostics"]["hypotheses_pruned"]
                    geom = {
                        "perspective": fb["perspective"] if measured else None,
                        "n_wires": len(wires),
                        "wires": [
                            {
                                "top": [round(float(x), 1) for x in w["top"]],
                                "bottom": [round(float(x), 1) for x in w["bottom"]],
                                "conf": w["conf"],
                                "fret_number": w["fret_number"],
                                "fallback": w["fallback"]
                            } for w in wires
                        ],
                        "n_rejected": len(fb["rejected"]),
                        "rejected_reasons": fb["diagnostics"]["rejected_reasons"],
                        "quality": {k: round(v, 2) for k, v in fb["quality"].items()},
                        "tracking": fb.get("tracking"),
                        "nut_lock": fb["diagnostics"]["nut_lock"],
                        "homography": fb["H"].tolist(),
                        "homography_inv": fb["Hinv"].tolist(),
                        "track_rect": fb["track_rect"].tolist(),
                        "fret_bounds": fb["bounds"].tolist(),
                        "usable_fret": fb["usable_fret"],
                        "string_margin": fb["string_margin"],
                        "rect_size": [fb["w"], fb["h"]],
                        "full_grid": None if grid is None else {
                            "homography_inv": grid["Hinv"].tolist(),
                            "sigma_px": [round(float(s), 2) for s in grid["sigma_px"]],
                            "usable": grid["usable"],
                            "trusted_mask": grid["trusted_mask"],
                            "trusted_max": grid["trusted_max"],
                        },
                    }

                entry = {
                    "frame": frame_idx,
                    "time_sec": round(t, 3),
                    "guitar": {
                        "class": guitar_name,
                        "confidence": guitar_conf,
                        "bbox": guitar_bbox,
                        "n_strings": n_strings
                    },
                    "hand": {
                        "bbox": [round(v, 1) for v in hand_box],
                        "confidence": round(hand_conf, 3)} if hand_box else None,
                    "scene_cut": cut,
                    "contact_reset": reset_contact,
                    "barre_enabled": barre,
                    "hand_crop": crop_box,
                    "handedness": handedness,
                    "landmarks_xy": landmarks_xy,
                    "landmarks_z": landmarks_z,
                    "world_landmarks": world,
                    "geometry_motion": motion.tolist() if motion is not None else None,
                    "geometry_input": observation(raw_wires, boundary),
                    "geometry_time": t,
                    "numbering": fb["numbering"] if fb else "lost",
                    "fretboard": geom,
                    "fingers": fingers,
                    "press_candidates": [{"string": s, "fret": f} for s, f in sorted(presses)],
                    "fretboard_active": fb is not None,
                }

                fjson.write(json.dumps(entry, ensure_ascii=False) + "\n")
                timings["jsonl_writing"] += time.perf_counter() - measure

                # --- 7) ВИДЕО / ОКНА ---
                stop = False
                if debug_video:
                    measure = time.perf_counter()

                    out.write(annotated)

                    if show:
                        cv2.imshow("Pipeline", annotated)
                        if ml.show_crop_window and crop_vis is not None:
                            scale = min(2.0, 640.0 / max(1, crop_vis.shape[1]))
                            cv2.imshow("Hand crop + MediaPipe", cv2.resize(crop_vis, None, fx=scale, fy=scale))
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            stop = True

                    timings["video_writing"] += time.perf_counter() - measure

                if frame_idx % 150 == 0 and settings.debug:
                    logger.info(f"[{t:.1f}s] frame {frame_idx}/{total} | guitar: {guitar_name} | candidates: {len(presses)}")
                    logger.info("timings: %s", {k: round(v, 3) for k, v in timings.items()})
                frame_idx += 1
                if progress is not None:
                    progress(frame_idx, total)
                if stop:
                    break

        tracker.finish(frame_idx / fps)
        if not frame_idx:
            raise ValueError(f"No readable frames in {video_path_str}")

        for ev in tracker.events:
            for p in ev["pressed"]:
                midi = ml.tuning[str(n_strings)][str(p["string"])] + p["fret"]
                p["midi_note"] = midi
                p["note"] = ml.note_names[midi % 12] + str(midi // 12 - 1)

        summary = {
            "video": video_path_str,
            "frames_processed": frame_idx,
            "scene_cuts": scene_cuts,
            "pose_calls": pose_calls,
            "flow_frames": flow_frames,
            "barre_candidate_frames": barre_frames,
            "accepted_pose_search": {"evaluated": hypotheses_tried, "pruned": hypotheses_pruned},
            "source_fps": fps,
            "processing_time_sec": round(time.perf_counter() - t0, 1),
            "guitar_class_final": guitar_name,
            "guitar_votes": verdict.votes,
            "guitar_confidence": guitar_conf,
            "timings_sec": {key: round(value, 6) for key, value in timings.items()},
            "guitar_timeline": verdict.samples,
            "n_strings": n_strings,
            "press_events": tracker.events,
            "config": {
                "FIRST_WIRE_IS_NUT": geometry.cfg.first_is_nut,
                "geometry": asdict(geometry.cfg),
                "POSE_STRIDE": ml.pose_stride,
                "ADAPTIVE_POSE": adaptive_pose,
                "BARRE": barre,
                "CLS_MAX_SAMPLES": ml.cls_max_samples,
                "CLS_PERIOD_SEC": ml.cls_period_sec,
                "MIN_STABLE_FRAMES": ml.min_stable_frames,
                "strings_top_to_bottom": strings_map,
                "tuning_midi": ml.tuning[str(n_strings)]
            }
        }

        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        logger.info(f"Done. Guitar class: {guitar_name}. Press events: {len(tracker.events)}")
        logger.info("JSONL: %s, summary: %s", frames_jsonl_path, summary_json_path)
