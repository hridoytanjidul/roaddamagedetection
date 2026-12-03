# Database design

SQLite file `data/app/road_damage.db`, schema version 1. Generated from `src/database/models.py` by `python -m src.database.export_schema`.

```mermaid
erDiagram
    CAPTURES ||--o{ DETECTIONS : "contains"
    CAPTURES {
        integer id PK
        varchar kind
        varchar original_name
        varchar media_path
        varchar result_path
        varchar status
        float progress
        text error
        varchar model_name
        float conf_threshold
        integer width
        integer height
        integer frames_processed
        float duration_s
        datetime captured_at
        datetime created_at
        float lat
        float lon
        varchar gps_source
        float gps_accuracy_m
        text summary_json
    }
    DETECTIONS {
        integer id PK
        integer capture_id FK
        varchar class_code
        float confidence
        float x1
        float y1
        float x2
        float y2
        integer frame_idx
        float time_s
        integer track_id
        integer frames_seen
        float lat
        float lon
        varchar gps_source
        float gps_accuracy_m
        datetime detected_at
    }
```

One capture (an uploaded photo, an uploaded video or one live-camera session) has zero or more detections. Deleting a capture deletes its detections (`ON DELETE CASCADE`).

Rules enforced by the database (CHECK constraints): `kind`, `status`, `class_code` and `gps_source` only take the listed values; `confidence` is between 0 and 1; latitude and longitude are either both present or both NULL, and within ±90 / ±180.

## `captures`

| Column | Type | Null | Meaning |
|---|---|---|---|
| `id` | INTEGER | no | primary key |
| `kind` | VARCHAR(10) | no | image, video or live |
| `original_name` | VARCHAR(255) | yes | file name as uploaded |
| `media_path` | VARCHAR(500) | yes | uploaded file, relative to media/ |
| `result_path` | VARCHAR(500) | yes | annotated image / video, relative to media/ |
| `status` | VARCHAR(12) | no | queued, processing, done or failed |
| `progress` | FLOAT | no | 0–1 while a video is processed |
| `error` | TEXT | yes | error message when status = failed |
| `model_name` | VARCHAR(255) | yes | weights file used for detection |
| `conf_threshold` | FLOAT | yes | minimum confidence used |
| `width` | INTEGER | yes | image / frame width in pixels |
| `height` | INTEGER | yes | image / frame height in pixels |
| `frames_processed` | INTEGER | yes | video / live: frames checked |
| `duration_s` | FLOAT | yes | video / live: length in seconds |
| `captured_at` | DATETIME | yes | photo EXIF time or live session start (local time) |
| `created_at` | DATETIME | no | when the row was created (local time) |
| `lat` | FLOAT | yes | photo: camera latitude (EXIF or typed in) |
| `lon` | FLOAT | yes | photo: camera longitude |
| `gps_source` | VARCHAR(10) | yes | exif, manual, browser or gpx |
| `gps_accuracy_m` | FLOAT | yes | reported horizontal accuracy in metres, if known |
| `summary_json` | TEXT | yes | processing summary (frames, speed, GPS-track matching) |

## `detections`

| Column | Type | Null | Meaning |
|---|---|---|---|
| `id` | INTEGER | no | primary key |
| `capture_id` | INTEGER | no | the photo / video / live session it belongs to |
| `class_code` | VARCHAR(3) | no | D00, D10, D20 or D40 |
| `confidence` | FLOAT | no | model confidence 0–1 (video / live: best over the track) |
| `x1` | FLOAT | yes | box left (pixels; photos and live) |
| `y1` | FLOAT | yes | box top |
| `x2` | FLOAT | yes | box right |
| `y2` | FLOAT | yes | box bottom |
| `frame_idx` | INTEGER | yes | video / live: first frame the instance was seen |
| `time_s` | FLOAT | yes | video / live: seconds from the start |
| `track_id` | INTEGER | yes | video / live: tracker id |
| `frames_seen` | INTEGER | yes | video / live: frames the instance appeared in |
| `lat` | FLOAT | yes | camera latitude when detected (NULL = no GPS) |
| `lon` | FLOAT | yes | camera longitude when detected |
| `gps_source` | VARCHAR(10) | yes | exif, manual, browser or gpx |
| `gps_accuracy_m` | FLOAT | yes | reported horizontal accuracy in metres, if known |
| `detected_at` | DATETIME | no | when the detection was stored (local time) |
