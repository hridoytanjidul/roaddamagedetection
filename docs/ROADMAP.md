# Project roadmap

**Road Damage Detection Using Deep Learning with Real-Time Road Damage Mapping**

Each phase ends with a review. The next phase starts only after confirmation.

| # | Phase | Main deliverables | Runs on | Status |
|---|---|---|---|---|
| 0 | Planning | Dataset and model choice, methodology, architecture | — | done |
| 1 | Setup + dataset preparation | Skeleton, environment, download, audit, de-duplication, leakage-safe split, YOLO dataset, EDA figures | Mac | done |
| 2 | YOLO training | Kaggle notebook, YOLO26s + YOLO11s runs, `best.pt`, loss curves | Kaggle GPU | done (2026-12-04): YOLO26s stopped early at epoch 81 (best 61, val mAP@0.5:0.95 0.331); YOLO11s ran 100 epochs (best 84, val 0.322) |
| 3 | Evaluation (+ optional CNN) | Test-set P/R/F1, mAP@0.5, mAP@0.5:0.95, per-class AP, confusion matrix, error analysis | Mac | done: YOLO26s test mAP@0.5 0.632, mAP@0.5:0.95 0.328 (YOLO11s 0.624 / 0.319); leakage check clean; 24 FPS on the M1 GPU |
| 4 | Inference & real-time | Image / video / webcam modules, tracking-based counting, export | Mac | code done and tested (webcam tested with a video file as the source) |
| 5 | GPS & geotagging | EXIF, GPX sync, browser GPS, NMEA reader, distance-based de-duplication | Mac + phone | done: EXIF, browser GPS, GPX / NMEA track sync for videos, distance-based merging. Live USB-receiver reading not built (needs hardware + pyserial). |
| 6 | Database | ERD, `schema.sql`, SQLAlchemy models, CRUD, tests | Mac | done: SQLAlchemy models, CRUD, schema versioning with automatic upgrade, ERD + `schema.sql` in docs/database/, tests |
| 7 | Web application | FastAPI backend and HTML frontend: dashboard, image, video, live | Mac + phone | done and tested; runs the trained YOLO26s |
| 8 | Map & reports | Leaflet map, class colours, filters, heatmap, CSV/PDF export | Mac | done (built with the web app); Folium maps for the thesis still to do |
| 9 | Optimisation & experiments | Model size, quantisation, input size, cross-country, robustness, field test | Kaggle + Mac | E1–E5 done (results/experiments/SUMMARY.md); FP16 adopted in the app. E6–E8 need own footage or labels; E3b/E4b/E5b need extra GPU time. |
| 10 | Documentation & demo | Thesis chapters, UML diagrams, verified IEEE references, demo script | — | all chapters, abstract and conclusion written from measured results; Word build; demo script. Left for the author: student ID, supervisor, date, acknowledgements, confirming the title-page fields. |

## Key decisions (Phase 0)

* **Dataset:** RDD2022 (Arya et al., *Geoscience Data Journal* 11(4), 2024; DOI 10.6084/m9.figshare.21431547).
  - Subsets used: Japan, India, Czech, United_States, China_MotorBike.
  - Norway is excluded: 10.6 GB of very wide images, where thin cracks vanish at 640 px.
  - China_Drone is excluded: its aerial view doesn't match a vehicle camera.
  - RDD2022 test folders have no labels, so our own test split comes from the labelled train folders.
  - Licence: CC BY-SA 4.0 (dataset README; figshare lists CC BY 4.0). We follow the stricter one.
* **Model:** Ultralytics YOLO26s as the primary candidate, YOLO11s as the baseline and YOLOv8s as an optional reference. The final model is chosen by measured validation mAP@0.5:0.95 and latency on the Mac. Ultralytics is AGPL-3.0.
* **Stack:**
  - PyTorch (via Ultralytics) and OpenCV.
  - FastAPI with Jinja2 templates and hand-written CSS (no Bootstrap, so the app works offline apart from map tiles).
  - Leaflet (app map) and Folium (static thesis maps).
  - SQLite via SQLAlchemy.
  - ReportLab for PDF reports.
* **GPS:** always the camera's position, never inferred from pixels. Sources:
  - phone browser geolocation over HTTPS;
  - EXIF tags in photos;
  - a GPX track synced to video;
  - a USB NMEA receiver.

  No GPS means the location is stored as NULL and the record is left off the map.
* **Augmentation:** online, training images only (see [configs/augmentation.yaml](../configs/augmentation.yaml)). No rotation and no vertical flip, because rotation would turn longitudinal cracks into transverse ones.

## Candidate experiments (Phase 9)

All of these produce measurable results. Any novelty claim must be checked against the literature first.

| ID | Experiment | What it measures |
|---|---|---|
| E1 | YOLOv8 vs YOLO11 vs YOLO26, sizes n and s | mAP, parameters, GFLOPs, M1 latency |
| E2 | FP32 vs FP16 vs INT8 export | Accuracy drop vs speed-up |
| E3 | Input size 640 vs 960 | Per-class AP for thin cracks (D00, D10) |
| E4 | Leave-one-country-out training | Domain shift between countries |
| E5 | Synthetic dark / rain / fog stress test, then training with photometric augmentation | mAP drop and recovery |
| E6 | Per-frame vs tracked vs manual counts on recorded video | Counting accuracy |
| E7 | Bounding-box-area severity proxy vs a small hand-labelled subset | Agreement (Cohen's κ) |
| E8 | Field test on local roads with your own footage and GPS | Real-world performance |
