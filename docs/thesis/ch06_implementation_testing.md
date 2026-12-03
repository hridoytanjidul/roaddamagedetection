# Implementation and testing

## Technology

The system is written in Python, with HTML, CSS and JavaScript for the pages. It has about 7,100 lines of its own code, not counting bundled libraries. @tbl:stack lists the main components and the exact versions used.

Table: Main software components. {#tbl:stack}

| Purpose | Component | Version |
|---|---|---|
| Language (application) | Python | 3.11.18 |
| Deep learning | PyTorch [@paszke2019pytorch] | 2.15.0 |
| Detection, training, tracking | Ultralytics (YOLO26, YOLO11, ByteTrack) | 8.4.216 |
| Image and video processing | OpenCV [@bradski2000opencv] | 5.1.0 |
| Splitting | scikit-learn [@pedregosa2011sklearn] | 1.9.1 |
| Perceptual hashing | ImageHash | 4.3.2 |
| Web server and API | FastAPI [@ramirez_fastapi] with Uvicorn | 0.165.1 / 0.55.0 |
| Database | SQLite through SQLAlchemy | SQLAlchemy 2.1.9 |
| PDF reports | ReportLab | 5.1.3 |
| Map | Leaflet [@agafonkin_leaflet] with Leaflet.heat | 1.9.4 / 0.2.0 |
| Model export (experiments) | ONNX Runtime [@onnxruntime] | 1.32.0 |
| Tests | pytest | 9.2.0 |
| Training environment (Kaggle) | Python 3.13.16, PyTorch 2.11.0 (CUDA 13.0), 2 × Tesla T4 | — |

## Project structure

Table: Project structure. {#tbl:structure}

| Folder | Contents |
|---|---|
| `src/data_prep/` | download, audit, de-duplication, split, conversion, verification, dataset figures |
| `src/training/` | training script with speed-test and time-budget modes |
| `src/evaluation/` | test evaluation, latency benchmark, model comparison |
| `src/inference/` | detector wrapper, box drawing, tracking-based counting, image and video pipelines |
| `src/realtime/` | desktop webcam loop |
| `src/gps/` | EXIF reading, GPX/NMEA tracks, video start time, distance and merging |
| `src/database/` | tables, sessions and schema upgrades, CRUD functions, schema export |
| `src/reports/` | CSV and PDF reports |
| `src/experiments/` | experiments E2–E6 |
| `backend/` | FastAPI application and detection engine |
| `frontend/` | page templates, styles, scripts and bundled libraries |
| `notebooks/` | Kaggle training notebook |
| `tests/` | automated tests |

Every step can be run from the command line, for example `python -m src.data_prep.split` or `python -m backend`. The README documents each command.

## Problems met during implementation

Several practical problems shaped the final design. They are recorded here because each one could recur in similar projects.

* **Dataset blocked from the cloud.** Downloading the RDD2022 archive inside the Kaggle notebook was refused with HTTP 403, although the same request worked from the laptop. The prepared dataset was therefore uploaded to Kaggle as a private dataset, and the notebook checks it against the split before training.
* **INT8 quantisation destroyed the detections at first.** Quantising the whole exported model gave a mean average precision of zero. The detection head outputs box coordinates (0–640) and class scores (0–1) in one tensor, so a single 8-bit scale rounds every score to zero. Keeping the head in floating point solved the problem.
* **Core ML export failed.** Apple's Core ML converter (coremltools 9.0) does not support PyTorch 2.15, so the Core ML format could not be evaluated. This limitation is reported in experiment E2.
* **The library changed installed packages.** During an export, the Ultralytics library automatically installed a different NumPy version. The experiments therefore disable its automatic package installation, and the pinned versions were restored.
* **GPU access from several threads.** Concurrent inference from the web server's threads is unsafe on Apple's MPS backend. A single GPU lock and separate model instances per task (photo, live, video) solved this.
* **Browser frame scheduling.** The first live-camera loop was scheduled with the browser's animation-frame callback. That callback is throttled in background or headless tabs, which limited the test to 1 frame per second. Scheduling the next frame as soon as the server answers raised the live rate to about 20 frames per second in the same test.
* **Database constraint change.** Adding the "gpx" location source required changing a CHECK constraint. SQLite cannot alter one, so a versioned upgrade that rebuilds the tables was implemented (Chapter 5).

## Testing

### Automated tests

46 automated tests (pytest) check the system's logic (@tbl:tests). They run in about 12 seconds and all pass.

Table: Automated tests. {#tbl:tests}

| Test file | Tests | What is checked |
|---|---|---|
| `test_data_prep.py` | 7 | VOC→YOLO conversion, box cleaning, hash distance, grouping, that the split keeps groups together with 70/15/15 proportions |
| `test_inference.py` | 6 | unique counting (minimum hits, majority vote), box drawing |
| `test_webapp.py` | 13 | EXIF GPS reading, coordinate validation, database rules and cascade delete, filters, CSV/PDF reports, every page and API route, photo upload with GPS, rejection of wrong file types, the live-camera API |
| `test_gps.py` | 10 | GPX and NMEA parsing (including checksum and no-fix sentences), interpolation and gap handling, video start time, haversine distance, merging of repeat sightings, the database upgrade, locating video detections at the last-seen time |
| `test_experiments.py` | 10 | repeatability and strength of each synthetic corruption, the guard that keeps development-model numbers out of the results, parsing of manual counts |

### End-to-end tests

The application was also tested through a real browser, in a separate copy of the application with its own temporary database. Headless Chrome was controlled through its DevTools protocol, with a fake camera that played a test clip and an emulated GPS position.

The tests covered:

* uploading photos and a video;
* a full live-camera session (start, live boxes and counts, stop and save);
* the map in dot and heatmap views;
* the reports;
* matching a video to a test GPS track: correct positions, merging within 10 m, and a clear message when the clock offset is wrong.

Screenshots of every page were reviewed for layout errors. Problems found this way were fixed:

* bars missing from the dashboard chart;
* overlapping labels in the figures;
* the throttled live loop described above.

The test coordinates were made up for testing only and were never stored in the real database.

### Pipeline checks

* **Dataset verification.** Before training, `verify.py` recounts images and boxes per split and stops on any mismatch. This check passed on Kaggle.
* **Placeholder protection.** During development, all evaluation and experiment scripts were run end-to-end with a one-epoch placeholder model. The scripts refuse to write such placeholder numbers into the results folder. All numbers in Chapter 7 come from the trained models.
