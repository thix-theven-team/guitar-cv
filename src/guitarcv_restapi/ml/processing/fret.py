import numpy as np


from guitarcv_restapi.core import settings
from guitarcv_restapi.ml.processing.fret_geometry import (
    FALLBACK_KEYPOINT_CONF,
    Fret,
    FretboardTracker,
    FretGeometryConfig,
    build_fretboard_model,
)



def extract_fret_wires(res, pose_conf, kp_conf):
    """Select visible endpoints along the dominant axis, including horizontal wires.

    Mark vertical box estimates as fallback when fewer than two keypoints pass.
    """
    wires = []
    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
        return wires
    kxy = res.keypoints.xy.cpu().numpy()                     # (N, K, 2)
    kconf = res.keypoints.conf
    kconf = kconf.cpu().numpy() if kconf is not None else np.ones(kxy.shape[:2])
    boxes_xyxy = res.boxes.xyxy.cpu().numpy()
    for i in range(len(res.boxes)):
        box_conf = float(res.boxes.conf[i])
        if box_conf < pose_conf:
            continue
        pts, confs = kxy[i], kconf[i]
        good = np.flatnonzero(confs >= kp_conf)
        fallback = False
        if len(good) >= 2:
            axis = int(np.argmax(np.ptp(pts[good], axis=0)))
            top_i = good[np.argmin(pts[good, axis])]
            bot_i = good[np.argmax(pts[good, axis])]
            top, bot = pts[top_i], pts[bot_i]
            top_conf, bot_conf = float(confs[top_i]), float(confs[bot_i])
        else:
            x1, y1, x2, y2 = boxes_xyxy[i]
            cx = (x1 + x2) / 2
            top, bot = np.array([cx, y1]), np.array([cx, y2])
            top_conf = bot_conf = FALLBACK_KEYPOINT_CONF
            fallback = True
        if np.linalg.norm(bot - top) < 5:
            continue
        wires.append({"top": top.astype(float), "bottom": bot.astype(float),
                      "mid": ((top + bot) / 2).astype(float),
                      "conf": round(box_conf, 3),
                      "top_conf": top_conf, "bottom_conf": bot_conf,
                      "fallback": fallback})
    return wires



def sort_wires_nut_first(wires, nut_side_fallback="right"):
    """Сортировка вдоль оси грифа (PCA) + определение стороны порожка:
    у головки грифа промежутки между ладами БОЛЬШЕ (мензура, 2^(-1/12)).
    Оставлена для совместимости: build_fretboard теперь сортирует сам."""
    if len(wires) < 2:
        return wires
    mids = np.array([w["mid"] for w in wires])
    mean = mids.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((mids - mean).T))
    axis = evecs[:, np.argmax(evals)]
    t = (mids - mean) @ axis
    order = np.argsort(t)
    wires = [wires[i] for i in order]
    t = t[order]
    if len(wires) >= 4:
        gaps = np.diff(t)
        k = min(3, max(1, len(gaps) // 2))
        if gaps[:k].mean() < gaps[-k:].mean():   # начало — плотная сторона (корпус)
            wires = wires[::-1]
    else:
        if nut_side_fallback == "right" and wires[0]["mid"][0] < wires[-1]["mid"][0]:
            wires = wires[::-1]
    return wires



def get_fret_config(
    rect_h=settings.ml_pipeline_settings.rect_h,
    first_is_nut=settings.ml_pipeline_settings.first_wire_is_nut,
):
    """Конфиг геометрии из settings.ml_pipeline_settings.fret. Параметры со значением None
    берутся по умолчанию, а rect_h, first_is_nut, nut_side, min_confidence и
    min_keypoint_visibility — из общих настроек (rect_h, first_wire_is_nut,
    nut_side_fallback, pose_conf, kp_conf)."""
    ml = settings.ml_pipeline_settings
    fret = ml.fret
    derived = {
        "rect_h": float(rect_h),
        "first_is_nut": bool(first_is_nut),
        "nut_side": ml.nut_side_fallback,
        "min_confidence": float(ml.pose_conf),
        "min_keypoint_visibility": float(ml.kp_conf),
    }
    overrides = {k: v for k, v in derived.items() if getattr(fret, k) is None}
    return FretGeometryConfig.from_settings(fret, **overrides)



def make_fretboard_tracker():
    return FretboardTracker(get_fret_config())



def wires_to_frets(wires):
    return [
        Fret(
            left_point=np.asarray(w["top"], dtype=float),
            right_point=np.asarray(w["bottom"], dtype=float),
            confidence=float(w.get("conf", 1.0)),
            visibility=(float(w.get("top_conf", 1.0)), float(w.get("bottom_conf", 1.0))),
            fallback=bool(w.get("fallback", False)),
        )
        for w in wires
    ]



def build_fretboard(
    wires,
    rect_h=settings.ml_pipeline_settings.rect_h,
    first_is_nut=settings.ml_pipeline_settings.first_wire_is_nut,
    nut_hint=None,
    prior=None,
):
    """Робастная модель грифа по ладам. Возвращает dict с теми же ключами, что и раньше
    (H, Hinv, w, h, u, bounds), плюс wires / rejected / quality / fret_numbers.
    nut_hint — положение нулевого порожка (2 точки в кадре) из FretboardTracker.nut_hint:
    по нему нумерация ладов привязывается к nut и не «прыгает» при пропажах порожков.
    prior — предыдущая модель трекера (FretboardTracker.prior): проверяется на новых детекциях
    раньше перебора гипотез, чтобы плотность сетки не «скакала».
    None — если надёжную модель построить не удалось (используется кэш трекера)."""
    cfg = get_fret_config(rect_h, first_is_nut)
    return build_fretboard_model(wires_to_frets(wires), cfg, nut_hint, prior)



def string_positions(h, n_strings, margin=0.05):
    """v-координаты струн в rect-пространстве: от margin до 1-margin ширины грифа."""
    if n_strings < 2:
        return np.array([h / 2.0])
    return h * np.linspace(margin, 1.0 - margin, n_strings)



def locate_on_fretboard(rect_xy, fb, n_strings, strings_map):
    """(u, v) -> {string, fret} или None, если палец вне грифа."""
    u, v = float(rect_xy[0]), float(rect_xy[1])
    h = fb["h"]
    if not (-settings.ml_pipeline_settings.v_margin * h <= v <= (1 + settings.ml_pipeline_settings.v_margin) * h):
        return None
    b = fb["bounds"]
    if u < b[0] or u >= b[-1]:
        return None
    fret = int(np.searchsorted(b, u, side="right"))      # лад 1..len(b)-1 (номер абсолютный)
    row = int(np.argmin(np.abs(string_positions(h, n_strings, fb.get("string_margin", 0.05)) - v)))
    row = min(max(row, 0), n_strings - 1)


    return {"string": int(strings_map[row]), "fret": fret}
