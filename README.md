# Road Damage Detection Using Deep Learning with Real-Time Road Damage Mapping

Final Year Project (CSE). A YOLO-based system that detects four kinds of road damage and puts each detection on an interactive map using GPS from the capturing device:

* **D00** longitudinal crack
* **D10** transverse crack
* **D20** alligator crack
* **D40** pothole

The build plan and current status are in [docs/ROADMAP.md](docs/ROADMAP.md).

**Results:** test-set numbers for both models are in [results/evaluation/model_comparison.md](results/evaluation/model_comparison.md), generated from the evaluation files. **Project page:** https://roaddamagedetection-eight.vercel.app

---

## 1. Setup (macOS / Linux)

You need Python 3.11. This project uses [uv](https://docs.astral.sh/uv/), which installs Python without admin rights.

```bash
cd hridoy1                                   # the project root
uv python install 3.11
uv venv .venv --python 3.11
source .venv/bin/activate                    # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt           # or: pip install -r requirements.txt
python -m pytest -q                          # quick self-test of the data-prep logic
```

Run **every command from the project root**, as `python -m src.<module>`. That way Python can find the `src` package.

## 2. Phase 1 — dataset preparation

Run the whole pipeline in one go:

```bash
bash scripts/prepare_data.sh
```

The script runs these steps in order:

| Step | Command | What it does | Main output |
|---|---|---|---|
| 1 | `python -m src.data_prep.download` | Downloads only the selected countries from the 13.26 GB RDD2022 zip (about 2.5 GB) using HTTP range requests, checks CRC-32 and extracts train images and XMLs | `data/raw/RDD2022/` |
| 2 | `python -m src.data_prep.audit` | Finds corrupt images, missing or orphan annotations, unknown labels and invalid boxes, and clips boxes to the image | `data/interim/images.csv`, `boxes.csv`, `results/data_audit/audit_report.json` |
| 3 | `python -m src.data_prep.dedup` | Finds exact (MD5) and near-duplicate (pHash) images and groups them | `data/interim/groups.csv`, `dedup_report.json`, figures |
| 4 | `python -m src.data_prep.split` | Makes a 70/15/15 split, stratified and grouped so no near-duplicate crosses splits, then runs a leakage check | `data/interim/split.csv`, `split_report.json` |
| 5 | `python -m src.data_prep.convert` | Converts VOC XML to YOLO txt and builds the final dataset folder | `data/processed/rdd2022_yolo/`, `configs/data.yaml` |
| 6 | `python -m src.data_prep.analyze` | Class distribution, per-country and per-split balance, box geometry | `results/figures/data/*.png`, `dataset_summary.md` |
| 7 | `python -m src.data_prep.visualize`<br>`python -m src.data_prep.augment_preview` | Draws ground-truth boxes on samples and previews training augmentation | `results/figures/data/samples_*.png`, `augmentation_preview.png` |

Each step reads the previous step's output, so you can re-run any single step on its own. Useful options:

```bash
python -m src.data_prep.download --list                       # show country zips and sizes
python -m src.data_prep.download --countries Japan India      # different subset
python -m src.data_prep.dedup --threshold 8                   # stricter/looser near-duplicate rule
python -m src.data_prep.convert --max-side 1280               # shrink very large images
```

## 3. Phase 2 — training on Kaggle

Training runs on Kaggle's free GPUs. The full walkthrough is in [docs/KAGGLE_GUIDE.md](docs/KAGGLE_GUIDE.md). In short:

```bash
python scripts/make_kaggle_bundle.py        # → dist/rdd_kaggle_bundle.zip (code + split, ~1 MB)
```

1. Upload the zip to Kaggle as a private dataset.
2. Import `notebooks/02_train_yolo_kaggle.ipynb`.
3. Choose **GPU T4 x2** and turn **Internet** on.
4. Run the speed test, then the full training.

On Kaggle the notebook uses the prepared dataset uploaded as a private Kaggle dataset (figshare refused downloads from Kaggle's servers), and checks that it is identical to the split (`python -m src.data_prep.verify`). When a run finishes, `python scripts/install_trained_model.py --model yolo26s` downloads and installs it.

Quick local smoke test of the training code (about 3 minutes, any machine):

```bash
python -m src.training.train_yolo --model yolo26n.pt --epochs 1 --fraction 0.01 --imgsz 320 --batch 8
```

## 3b. Phase 3 — evaluation (test split)

When a Kaggle run has finished, one command downloads it, installs it in `models/` and runs everything below:

```bash
python scripts/install_trained_model.py --model yolo26s      # then --model yolo11s
```

Or step by step:

```bash
python -m src.evaluation.evaluate_yolo --weights models/yolo26s_640/weights/best.pt --name yolo26s
python -m src.evaluation.benchmark     --weights models/yolo26s_640/weights/best.pt --name yolo26s
python -m src.evaluation.compare_runs  --runs yolo26s=models/yolo26s_640 yolo11s=models/yolo11s_640
```

These write `results/evaluation/<name>/`:
* `metrics.json`
* `per_class.csv`
* `confusion_matrix.csv`
* `image_level.json`
* `leakage_check.json`
* `benchmark_*.json`
* the plots

`compare_runs` also writes `results/evaluation/model_comparison.csv` and `results/figures/training/training_curves.png`. How to read every number: [docs/metrics_explained.md](docs/metrics_explained.md).

## 3c. Phase 4 — detection on images, videos and live camera

```bash
python -m src.inference.image  photo.jpg  [folder/ ...]                 # → media/results/images/<time>/
python -m src.inference.video  drive.mp4  [--stride 2] [--no-track]     # → media/results/videos/<name>_<time>/
python -m src.realtime.webcam  [--source 0 | video.mp4 | http://phone-ip:8080/video] [--record]
```

Common options: `--weights` (default `models/yolo26s_640/weights/best.pt`), `--conf 0.25`, `--device mps|cpu` and `--fp32`. On a GPU the detector uses 16-bit inference by default (about 20 % faster with the same accuracy, experiment E2). Ultralytics 8.4 warns that its `half` option is deprecated; it still works in the pinned version.

* **Images:** the output is the annotated image plus `detections.json` (class, confidence, box, counts).
* **Videos:** the output is an annotated H.264 MP4, plus:
  * `detections.csv`, one row per detection per frame;
  * `unique_damage.csv`, one row per *tracked* instance;
  * `summary.json`.

  Object tracking (ByteTrack) makes sure each pothole is counted once, not once per frame.
* **Live:** in the video window, press `q` to quit, `s` for a snapshot, `p` to pause.

## 3d. The website (Phase 7)

```bash
source .venv/bin/activate
python -m backend --port 8010        # then open http://127.0.0.1:8010
```

Press `Ctrl+C` in the terminal to stop it. If a port is taken by another program, the app says so; pick another number. On the development Mac, port 8000 is used by a different app, so these instructions use 8010.

| Page | What it does |
|---|---|
| Dashboard | Totals, damage found by type, recently checked items |
| Check photos | Upload one or more photos and get marked images. The photo's GPS tag (EXIF) puts it on the map; for photos without GPS you can type the location. |
| Check a video | Upload a video. It is processed in the background with tracking, so each damage instance is counted once. You get the marked video and CSV files. |
| Live camera | Uses the browser's camera. Damage is boxed live, counted once per tracked instance and saved with the device's GPS position. |
| Damage map | Leaflet map of every detection that has a location, colour-coded by class, with filters and a heatmap view |
| Reports | Filterable table plus CSV and PDF download |

**Model:** the app uses `models/yolo26s_640/weights/best.pt` (then `models/yolo11s_640/...`) when present. Otherwise it falls back to the 1-epoch development model and shows a warning on every page. To choose a model explicitly, use `--weights path/to/best.pt`.

**Where the data goes:**
* The database is `data/app/road_damage.db` (SQLite).
* Uploads are in `media/uploads/` and results in `media/results/web/`.

**Location is always the camera's position, never guessed from the picture:**
* photo EXIF GPS;
* the browser's GPS in live mode;
* a GPS track recorded while filming a video (see below);
* coordinates the user typed in.

Without any of these the location stays empty, and the detection appears in Reports but not on the map.

**Putting a video on the map.** A video file has no GPS position for each frame. Record a GPS track at the same time, either with a phone GPS-logger app that saves **GPX** or from a dashcam that writes an **NMEA** log. Then add the track on the upload form, or later on the video's page.
* Each counted damage instance gets the camera's track position from the last frame it was seen in. That is when the camera was closest to it.
* The video's start time is read from the MP4/MOV file. If the file has none, or the camera clock is wrong, type the start time and a clock offset.
* Instances that fall outside the track, or into a GPS gap longer than 30 s, get no position.
* Reading a USB GPS receiver live is not built in: it needs extra hardware and the `pyserial` package. Record its NMEA output to a file and upload that instead.

**Repeat sightings.** The same pothole photographed twice, or seen on two drives, gives two detections. On the map, choose **Combine within 5 / 10 / 25 m** to merge detections of the same class that are that close into one damaged spot. Phone GPS is typically accurate to 3–15 m outdoors, so 10 m is a sensible choice.

**Database design documents** (ER diagram and `schema.sql`, generated from the code):

```bash
python -m src.database.export_schema     # → docs/database/ERD.md and docs/database/schema.sql
```

An older database file is upgraded automatically when the app starts. A backup copy (`road_damage.db.bak-v<N>`) is kept first.

**External requirements:**
* The map tiles come from OpenStreetMap and need an internet connection.
* Everything else, including Leaflet and the font, is bundled.

**Using a phone:** browsers allow the camera and GPS only on `http://127.0.0.1` or on `https://` pages. To use the app from a phone on the same Wi-Fi:

1. Create a certificate with [mkcert](https://github.com/FiloSottile/mkcert).
2. Start the server like this:

   ```bash
   python -m backend --host 0.0.0.0 --port 8010 --ssl-certfile <cert>.pem --ssl-keyfile <key>.pem
   ```

3. Open `https://<your-Mac's-Wi-Fi-IP>:8010` on the phone.

## 3e. Phase 9 — experiments

```bash
python -m src.experiments.run_all --weights models/yolo26s_640/weights/best.pt     # E2–E5, about 1 hour on an M1
```

| ID | Script | Question |
|---|---|---|
| E2 | `src.experiments.e2_formats` | Accuracy and speed of FP32 / FP16 / ONNX / INT8 on this Mac |
| E3 | `src.experiments.e3_imgsz` | Does a larger input size (480–960 px) help thin cracks? |
| E4 | `src.experiments.e4_country` | Results per country on the test split |
| E5 | `src.experiments.e5_robustness` | Accuracy under synthetic dark, blur, fog, rain, JPEG and noise |
| E6 | `src.experiments.e6_counting` | Tracked counts vs a person's counts on your own videos |

* **Where results go:** `results/experiments/`.
* **Methods, rules and limitations:** [docs/phase9_experiments.md](docs/phase9_experiments.md).
* **The development model is blocked:** the scripts refuse to write its numbers into `results/`.

## 3f. Phase 10 — thesis and demo

```bash
python scripts/thesis_diagrams.py     # architecture, UML and ER diagrams -> docs/thesis/figures/
python scripts/build_thesis.py        # -> docs/thesis/build/thesis.docx (+ thesis.md, BUILD_REPORT.md)
```

* **Sources:** the chapters are Markdown files in `docs/thesis/`, and the references are in `docs/thesis/references.yaml`. Each reference was checked against its publisher or official page, and IEEE numbering is automatic.
* **Chapter 7 (Results)** is **generated** from the result files every time you build, so it always shows the real numbers.
* **What's left to write:** `BUILD_REPORT.md` lists what still needs writing. Fill in your name, ID and supervisor in `docs/thesis/front.yaml`.
* **In Word:** select all, then press F9 to build the table of contents and the lists of figures and tables.
* **Viva demo plan:** [docs/demo_script.md](docs/demo_script.md).

## 4. Project structure

| Folder / file | Purpose |
|---|---|
| `configs/` | `data.yaml` (generated; dataset paths and class names) and `augmentation.yaml` (training augmentation policy) |
| `data/raw/` | Untouched downloads, plus `download_manifest.json` (source, licence, checksums). *Not in git.* |
| `data/interim/` | Audit tables, hashes, groups and split lists. These are the dataset's paper trail. *Not in git.* |
| `data/processed/rdd2022_yolo/` | Final YOLO dataset: `images/`, `labels/`, a portable `data.yaml` and `dataset_card.md`. *Not in git.* |
| `src/config.py` | All paths, class codes, names and colours in one place |
| `src/plot_style.py`, `src/utils.py` | Shared figure style and small helpers |
| `src/data_prep/` | Phase 1 pipeline (table above) |
| `src/training/`, `src/evaluation/` | Phases 2–3: YOLO / CNN training, metrics, plots, benchmarks |
| `src/inference/` | Detector wrapper, image and video pipelines, `drawing.py` (box drawing, shared with Phase 1) |
| `src/realtime/` | Webcam loop, tracking, frame throttling |
| `src/gps/` | EXIF, GPX sync, NMEA reader, distance helpers |
| `src/mapping/` | Folium maps and heatmaps for the thesis |
| `src/database/` | SQL schema, SQLAlchemy models, CRUD |
| `src/reports/` | CSV and PDF report generators |
| `backend/` | FastAPI application (Phase 7) |
| `frontend/` | HTML templates and static JS/CSS (Phase 7–8) |
| `models/` | Trained weights. *Not in git.* |
| `media/` | Uploaded and processed images and videos. *Not in git.* |
| `results/` | Real metrics and figures that go into the thesis |
| `notebooks/` | Kaggle / Colab notebooks that call the `src/` code |
| `tests/` | `pytest` unit tests |
| `docs/` | Roadmap, diagrams, thesis material |

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from the project root using `python -m src....`, not `python src/....py` |
| Download interrupted | Run the download again; it resumes from the `.part` file |
| `CRC-32 MISMATCH` | The bad file is deleted automatically; run the download again |
| `No <country>/train folders` | Run the download step first |
| Figures look empty | Check `results/data_audit/audit_report.json` to see whether images were rejected |

## 6. Dataset credit and licence

RDD2022 by D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal and Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection," *Geoscience Data Journal*, vol. 11, no. 4, pp. 846–862, 2024. Available on figshare: DOI 10.6084/m9.figshare.21431547.

The images are licensed CC BY-SA 4.0 according to the dataset's GitHub README; the figshare record lists CC BY 4.0. This project follows the stricter licence. Ultralytics YOLO is licensed AGPL-3.0.
