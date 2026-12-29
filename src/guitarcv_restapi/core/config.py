import json
import os


from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any



# config.json is located in the repository root in local development and at
# /app/config.json in the Docker image
ROOT_PATH = Path(__file__).resolve().parents[3]



@dataclass(frozen=True, slots=True)
class FretSettings:
    """Параметры геометрии грифа (fret_geometry.py).

    None означает «взять значение по умолчанию из кода» (или из общих настроек пайплайна,
    если это указано в комментарии). В config.json задаются в ml_pipeline_settings.fret.
    """

    # Приоритет и расстояние между ладами
    right_priority: float | None = None  # вес лада справа: от 1 (самый левый) до 1 + значение (самый правый)
    min_fret_gap_px: float | None = None  # лады ближе этого расстояния (px кадра) не используются при построении сетки
    nut_side: str | None = None  # сторона порожка: left/right/top/bottom или auto (None -> nut_side_fallback)

    # Фильтры детекций
    min_confidence: float | None = None  # порог уверенности лада (None -> pose_conf)
    min_keypoint_visibility: float | None = None  # порог уверенности концов лада (None -> kp_conf)
    min_length_px: float | None = None  # минимальная длина проволоки, px
    min_length_ratio: float | None = None  # минимальная длина относительно медианной
    max_length_ratio: float | None = None  # максимальная длина относительно медианной
    max_angle_deg: float | None = None  # допустимый наклон относительно остальных, градусы
    dup_ratio: float | None = None  # порог дубликатов, доля медианной длины
    axis_thresh_ratio: float | None = None  # допуск отклонения от оси грифа, доля длины
    min_gap_ratio: float | None = None  # минимальное относительное расстояние между соседними ладами
    min_frets: int | None = None  # минимум ладов для построения модели

    # Модель грифа
    max_fret: int | None = None  # максимальный номер лада
    first_is_nut: bool | None = None  # первый найденный порожек считать нулевым (None -> first_wire_is_nut)
    first_fret_number: int | None = None  # номер первого найденного порожка, если он не 1
    scale_length_mm: float | None = None  # мензура, мм
    board_width_mm: float | None = None  # ширина грифа, мм
    rect_h: float | None = None  # высота выпрямленного грифа (None -> rect_h)
    string_margin: float | None = None  # отступ крайних струн от краёв грифа, доля ширины
    anchor_pool: int | None = None  # сколько лучших ладов участвует в переборе гипотез
    anchor_size: int | None = None  # ладов в одной гипотезе
    max_anchors: int | None = None  # ладов для уточнения модели
    max_hypotheses: int | None = None  # максимум проверяемых гипотез
    inlier_gap_ratio: float | None = None  # допуск совпадения лада с моделью: доля локального зазора между ладами в кадре
    inlier_min_px: float | None = None  # нижняя граница допуска совпадения, px
    inlier_max_px: float | None = None  # верхняя граница допуска совпадения, px
    unmatched_penalty: float | None = None  # штраф за предсказанный лад без детекции внутри найденного участка
    unmatched_tolerance: float | None = None  # доля ладов участка, которые можно не находить без штрафа
    max_perspective_ratio: float | None = None  # допустимое отношение локального масштаба у 1-го и 12-го лада
    try_double_step: bool | None = None  # проверять вариант «детектор пропускает каждый второй лад»
    prior_bonus: float | None = None  # бонус гипотезе, продолжающей предыдущую модель трекера
    align_wires: bool | None = None  # выравнивать линии ладов (только для отрисовки)
    parallel_iterations: int | None = None  # итераций выравнивания (отрисовка)
    parallel_strength: float | None = None  # сила выравнивания (отрисовка)
    seed: int | None = None  # seed случайного выбора гипотез

    # Нулевой порожек и нумерация
    nut_lock: bool | None = None  # привязывать нумерацию ладов к положению нулевого порожка
    max_number_shift: int | None = None  # максимальный сдвиг нумерации, ладов
    nut_match_px: float | None = None  # допуск привязки нумерации, px
    nut_prior_x: float | None = None  # примерная x нулевого порожка в кадре, px (нумерация в начале видео)
    nut_min_cutoff_hz: float | None = None  # частота среза фильтра нулевого порожка по горизонтали, Гц
    nut_beta: float | None = None  # адаптивность фильтра нулевого порожка
    nut_x_deadband_px: float | None = None  # мёртвая зона нулевого порожка по горизонтали, px
    nut_max_lag_px: float | None = None  # максимальное отставание нулевого порожка, px

    # Сглаживание по кадрам
    max_mean_error_px: float | None = None  # ошибка модели, выше которой кадр отбрасывается, px
    max_age_s: float | None = None
    require_anchor: bool | None = None
    max_misses: int | None = None  # сколько неудачных обновлений подряд держать кэш
    max_speed_px_s: float | None = None  # максимальная скорость грифа, px/с
    gate_slack_px: float | None = None  # запас к допустимому смещению, px
    max_dt_s: float | None = None  # ограничение паузы между обновлениями, с
    reacquire_updates: int | None = None  # сколько согласованных скачков принять как реальное смещение
    reacquire_min_inliers: int | None = None  # минимум ладов в модели для повторного захвата
    filter_min_cutoff_hz: float | None = None  # частота среза сглаживания остальных точек, Гц
    filter_beta: float | None = None  # адаптивность сглаживания
    track_last_fret: int | None = None  # опорные точки трекера: последний лад
    track_count: int | None = None  # опорные точки трекера: сколько ладов (0..track_last_fret), обе кромки

    # Накопление по времени и полная сетка
    pool_window_s: float | None = None  # окно накопления детекций ладов, с
    pool_min_frets: int | None = None  # минимум разных ладов в окне для построения сетки
    full_grid_max_fret: int | None = None  # до какого лада строить полную сетку
    full_grid_sigma_px: float | None = None  # лады с оценкой неопределённости выше этой считаются ненадёжными, px
    full_grid_sigma_scale: float | None = None  # множитель к оценке разброса (она занижает ошибку)



@dataclass(frozen=True, slots=True)
class MLPipelineSettings:
    device: str


    hand_imgsz: int
    pose_imgsz: int


    hand_conf: float
    pose_conf: float
    kp_conf: float
    cls_conf: float


    hand_pad: float
    pose_stride: int
    cls_period_sec: float
    cls_max_samples: int


    first_wire_is_nut: bool
    nut_side_fallback: str


    rect_h: int
    strings_6: tuple[int, ...]
    strings_4: tuple[int, ...]


    v_margin: float
    smooth_win: int
    min_stable_frames: int


    show_windows: bool
    show_crop_window: bool


    fingertips: dict[str, int]
    press_fingers: tuple[str, ...]
    finger_colors: dict[str, tuple[int, int, int]]


    tuning: dict[str, dict[str, int]]
    note_names: tuple[str, ...]


    fret: FretSettings = field(default_factory=FretSettings)



@dataclass(frozen=True, slots=True)
class Settings:
    app_env: str
    debug: bool
    create_debug_artifacts: bool


    data_dir: Path
    sqlite_path: Path
    upload_dir: Path
    result_dir: Path
    metadata_dir: Path
    temp_dir: Path
    log_dir: Path
    models_dir: Path
    mediapipe_model_path: Path


    allowed_video_mime_types: tuple[str, ...]


    ffprobe_timeout_seconds: float


    normalize_videos: bool
    normalized_video_extension: str
    ffmpeg_timeout_seconds: float
    video_codec: str
    fps: int
    max_video_dimension: int
    strip_audio: bool
    ml_mock_mode: bool


    cleanup_interval_seconds: int


    input_retention_seconds: int
    result_retention_seconds: int
    model_metadata_retention_seconds: int
    conversion_metadata_retention_seconds: int


    ml_pipeline_settings: MLPipelineSettings



def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()



def _load_ml_settings(data: dict[str, Any]) -> MLPipelineSettings:
    ml_data = dict(data)
    ml_data.setdefault("cls_period_sec", 0.2)
    ml_data.setdefault("cls_max_samples", 5)
    if type(ml_data["cls_max_samples"]) is not int or ml_data["cls_max_samples"] < 1:
        raise ValueError("cls_max_samples must be a positive integer")
    if not 0 <= ml_data["cls_period_sec"] < float("inf"):
        raise ValueError("cls_period_sec must be finite and nonnegative")
    if ml_data.get("pose_stride", 1) < 1:
        raise ValueError("pose_stride must be positive")


    for key in ("strings_6", "strings_4", "press_fingers", "note_names"):
        ml_data[key] = tuple(ml_data[key])


    ml_data["finger_colors"] = {
        name: tuple(color)
        for name, color in ml_data["finger_colors"].items()
    }


    ml_data["fret"] = _load_fret_settings(ml_data.get("fret") or {})


    return MLPipelineSettings(**ml_data)


_DEPRECATED_FRET_KEYS = {"inlier_thresh_ratio"}

_NON_NEGATIVE_FRET_KEYS = (
    "right_priority",
    "min_fret_gap_px",
    "max_speed_px_s",
    "gate_slack_px",
    "max_dt_s",
    "max_age_s",
    "nut_match_px",
    "nut_x_deadband_px",
    "nut_max_lag_px",
    "max_mean_error_px",
    "inlier_gap_ratio",
    "inlier_min_px",
    "inlier_max_px",
    "unmatched_penalty",
    "pool_window_s",
    "full_grid_sigma_px",
)



def _load_fret_settings(data: dict[str, Any]) -> FretSettings:
    if not isinstance(data, dict):
        raise ValueError("ml_pipeline_settings.fret must be a JSON object.")

    data = {key: value for key, value in data.items() if key not in _DEPRECATED_FRET_KEYS}
    known = {item.name for item in fields(FretSettings)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(
            "Unknown ml_pipeline_settings.fret keys: %s" % ", ".join(unknown)
        )

    fret = FretSettings(**data)

    if fret.nut_side not in {None, "auto", "left", "right", "top", "bottom"}:
        raise ValueError("fret.nut_side must be auto, left, right, top or bottom")
    for key in _NON_NEGATIVE_FRET_KEYS:
        value = getattr(fret, key)
        if value is not None and value < 0:
            raise ValueError("fret.%s must not be negative" % key)
    if fret.min_frets is not None and fret.min_frets < 2:
        raise ValueError("fret.min_frets must be at least 2")
    if fret.max_fret is not None and fret.max_fret < 1:
        raise ValueError("fret.max_fret must be positive")

    return fret



def load_settings(config_path: Path | None = None) -> Settings:
    if config_path is None:
        configured_path = os.environ.get("GUITARCV_CONFIG_PATH")
        config_path = (
            Path(configured_path)
            if configured_path
            else ROOT_PATH / "config.json"
        )


    config_path = config_path.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(
            "Configuration file not found: %s. Create config.json from "
            "config.json.example or set GUITARCV_CONFIG_PATH."
            % config_path
        )


    with config_path.open("r", encoding="utf-8") as config_file:
        data = json.load(config_file)


    if not isinstance(data, dict):
        raise ValueError("The configuration root must be a JSON object.")


    if "environment" in data:
        raise ValueError(
            "Unsupported legacy setting 'environment'; use 'app_env'."
        )


    base_dir = config_path.parent
    path_keys = (
        "data_dir",
        "sqlite_path",
        "upload_dir",
        "result_dir",
        "metadata_dir",
        "temp_dir",
        "log_dir",
        "models_dir",
        "mediapipe_model_path",
    )
    for key in path_keys:
        if key not in data:
            raise ValueError("Missing required configuration key: %s" % key)
        data[key] = _resolve_path(data[key], base_dir)


    data["allowed_video_mime_types"] = tuple(
        mime_type.strip().lower()
        for mime_type in data["allowed_video_mime_types"]
    )
    data["ml_pipeline_settings"] = _load_ml_settings(
        data["ml_pipeline_settings"]
    )


    settings = Settings(**data)


    if settings.app_env not in {"development", "production"}:
        raise ValueError("app_env must be either 'development' or 'production'")
    if settings.cleanup_interval_seconds <= 0:
        raise ValueError("cleanup_interval_seconds must be positive")
    if settings.ffprobe_timeout_seconds <= 0:
        raise ValueError("ffprobe_timeout_seconds must be positive")
    if settings.ffmpeg_timeout_seconds <= 0:
        raise ValueError("ffmpeg_timeout_seconds must be positive")
    if not settings.allowed_video_mime_types:
        raise ValueError("allowed_video_mime_types must not be empty")


    retention_values = (
        settings.input_retention_seconds,
        settings.result_retention_seconds,
        settings.model_metadata_retention_seconds,
        settings.conversion_metadata_retention_seconds,
    )
    if any(value < 0 for value in retention_values):
        raise ValueError("Retention durations must not be negative")


    # These are independently scanned/deleted by LocalStorage
    # Overlap would let cleanup mistake logs, model files or another storage area
    # for rudimentary/orphaned conversion artifacts
    storage_roots = {
        "upload_dir": settings.upload_dir,
        "result_dir": settings.result_dir,
        "metadata_dir": settings.metadata_dir,
        "temp_dir": settings.temp_dir,
    }
    storage_items = list(storage_roots.items())
    for index, (left_name, left_path) in enumerate(storage_items):
        for right_name, right_path in storage_items[index + 1:]:
            if (
                left_path == right_path
                or left_path.is_relative_to(right_path)
                or right_path.is_relative_to(left_path)
            ):
                raise ValueError(
                    "%s and %s must be separate, non-overlapping directories"
                    % (left_name, right_name)
                )


    protected_paths = {
        "log_dir": settings.log_dir,
        "models_dir": settings.models_dir,
    }
    for protected_name, protected_path in protected_paths.items():
        for storage_name, storage_path in storage_items:
            if (
                protected_path == storage_path
                or protected_path.is_relative_to(storage_path)
                or storage_path.is_relative_to(protected_path)
            ):
                raise ValueError(
                    "%s must not overlap %s"
                    % (protected_name, storage_name)
                )


    for protected_name, protected_path in (
        ("sqlite_path", settings.sqlite_path),
        ("mediapipe_model_path", settings.mediapipe_model_path),
    ):
        for storage_name, storage_path in storage_items:
            if protected_path.is_relative_to(storage_path):
                raise ValueError(
                    "%s must not be located inside %s"
                    % (protected_name, storage_name)
                )


    return settings



settings = load_settings()
