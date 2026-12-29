## Требования

- Python 3.12
- FFmpeg и FFprobe
- Docker и Docker Compose (для запуска в контейнере)
- Веса обученных YOLO-моделей:
  - `hand_model.pt`
  - `pose_model.pt`
  - `guitar_model.pt`

Веса моделей должны находиться в директории `models/`.

## Установка

После клонирования репозитория:

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

**Linux и macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Убедитесь, что FFmpeg и FFprobe доступны через `PATH`:

```bash
ffmpeg -version
ffprobe -version
```

## Конфигурация

Создайте `config.json` на основе шаблона:

```bash
cp config.json.example config.json
```

В Windows:

```powershell
Copy-Item config.json.example config.json
```

При необходимости отредактируйте пути и остальные параметры в `config.json`.

Основные настройки:

| Параметр | Назначение |
|---|---|
| `app_env` | Окружение приложения |
| `debug` | Включение подробного логирования |
| `data_dir` | Директория данных приложения |
| `sqlite_path` | Путь к базе SQLite |
| `upload_dir` | Загруженные видео |
| `result_dir` | Результирующие MIDI-файлы |
| `metadata_dir` | Метаданные ML-пайплайна |
| `temp_dir` | Временные файлы |
| `models_dir` | Веса YOLO-моделей |
| `ml_mock_mode` | Использование mock-реализации вместо ML-моделей |
| `normalize_videos` | Предварительная нормализация видео через FFmpeg |

Все относительные пути разрешаются относительно директории, содержащей `config.json`.

## Запуск ML-пайплайна отдельно

Поместите собственное видео в `data/videos/` (создайте папку при первом
запуске) или передайте путь к нему. Для короткого имени приоритет имеет
файл в текущем каталоге. Если его там нет, команда ищет в `data/videos/`.
Пример запуска из корня проекта

```bash
.venv/bin/python run_ml.py test5.mp4
```

После успешного инференса автоматически запускается визуализатор
`visualize_pipeline_result.py`. По умолчанию он сохраняет результат без открытия окна.
Для каждого запуска создаётся каталог `outputs/<имя видео>/<дата-время>/`.
Путь выводится в начале обработки. В активированном окружении доступны также
`python run_ml.py` и `python -m guitarcv_restapi.cv_test` с теми же аргументами.

```bash
# Быстрая проверка первых 2,5 секунды с сохранением каждого десятого кадра
python run_ml.py test5.mp4 -n 2.5 --snapshot-every 10 -o outputs/demo

# Повторно нарисовать сетку без загрузки моделей и показать результат
python run_ml.py --visualize-only outputs/demo --show

# Только инференс
python run_ml.py test5.mp4 --no-visualize

python run_ml.py --help
```

После установки через `pip install -e ".[dev]"` в активном окружении
доступны команды

```bash
guitarcv-ml test5.mp4 -n 5 -o outputs/demo
guitarcv-render --help
guitarcv-replay outputs/demo/frames.jsonl --summary outputs/demo/summary.json
guitarcv-postprocess --jsonl outputs/demo/frames.jsonl --summary outputs/demo/summary.json
```

Параметр `-n` (`--max-seconds`) задаёт длительность в секундах. Для лимита в кадрах используйте `--max-frames` вместо `-n`.

При явном выборе каталога через `-o` одноимённые результаты перезаписываются.
Если исходное видео переместили, передайте новый путь перед `--visualize-only`.
Повторная визуализация читает `frames.jsonl` и путь к видео из `summary.json`.
Для дополнительных настроек сетки используйте `python scripts/visualize_pipeline_result.py --help`.

| Файл | Содержимое |
|---|---|
| `fret_check.avi` | Итоговая визуализация грифа и пальцев |
| `fret_check.report.json` | Статистика геометрии |
| `frames.jsonl` | Покадровые наблюдения |
| `summary.json` | События нажатий и параметры обработки |
| `annotated.avi` | Отладочное видео при включённом `create_debug_artifacts` |
| `snapshots/` | PNG при указании `--snapshot-every` |

Визуализатор читает `frames.jsonl` последовательно. Номера кадров должны
возрастать, пропуски допускаются. Полная история ориентиров кисти и порожков
в оперативной памяти не хранится.

### Экспериментальное распознавание баррэ

```bash
python run_ml.py test5.mp4 -n 10 --barre --adaptive-pose 3
```

Опция `--barre` по умолчанию выключена. Она использует имеющиеся ориентиры
MediaPipe. Если оба межфаланговых угла указательного пальца не меньше 155°,
две крайние фаланги пересекают минимум три струны поперёк грифа и остаются
в одном ладу, появляются дополнительные кандидаты на нажатие. Без трёхмерных
ориентиров сохраняется обычная оценка по кончику. Положение пальца над
струнами само по себе не гарантирует физического контакта.

Проверяйте отметки `barre?` в видео, `fingers[].barre_strings` в кадре
и число таких кадров `barre_candidate_frames` в `summary.json`.
Трекер подтверждает каждую струну отдельно. Для сравнения двух режимов
на одной записи см. [повторный расчёт](docs/fret-geometry.md).

## Запуск REST API

Из корневой директории проекта:

```bash
uvicorn guitarcv_restapi.main:app --reload --host 127.0.0.1 --port 8000
```

После запуска документация API доступна по адресам:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

### Проверка обработки видео

Отправьте видео:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/submit-video \
  -F "video=@./path/to/video.mp4"
```

В ответе будет возвращён `conversion-id`.

Проверьте состояние обработки:

```bash
curl http://127.0.0.1:8000/api/v1/conversions/<conversion-id>
```

Возможные состояния:

- `processing` — обработка выполняется.
- `ready` — обработка завершена успешно.
- `failed` — при обработке произошла ошибка.

После завершения обработки скачайте MIDI-файл:

```bash
curl -L \
  http://127.0.0.1:8000/api/v1/conversions/<conversion-id>/result \
  -o output.mid
```

### Запуск без ML-моделей

Для проверки REST API без загруженных весов моделей установите в `config.json`:

```json
"ml_mock_mode": true
```

В этом режиме используется mock-реализация ML-адаптера, возвращающая заранее определённые тестовые ноты.

После проверки верните значение `false`, чтобы использовать настоящие ML-модели.

## Запуск через Docker Compose

Создайте директорию для постоянного хранения данных:

```bash
mkdir -p data
```

На Linux предоставьте пользователю контейнера (UID/GID `10001`) права на запись:

```bash
sudo chown -R 10001:10001 data
```

Соберите образ и запустите приложение:

```bash
docker compose up -d --build
```

Просмотр логов:

```bash
docker compose logs -f api
```

Остановка:

```bash
docker compose down
```

API доступен на `127.0.0.1:4500`. Для доступа извне предполагается использование reverse proxy, например Caddy.

Пример конфигурации Caddy:

```caddy
your-domain.example {
    reverse_proxy 127.0.0.1:4500
}
```

## Тестирование

Запуск тестов:

```bash
pytest
```

Дополнительные проверки:

```bash
flake8 src tests
mypy src
```

Тесты не требуют весов ML-моделей и используют временные директории и тестовые базы данных SQLite.
