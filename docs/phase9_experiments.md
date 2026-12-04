# Phase 9: experiments

This document describes the experiments that go beyond the main evaluation (Phase 3). For each one it gives:

* the question;
* the method;
* how to run it;
* what it can and cannot show.

It contains **no results**. Every number comes from running the scripts on the trained model. The scripts write their results to `results/experiments/<experiment>/`:

* `summary.md`;
* `results.csv` / `results.json`;
* the figures.

`results/experiments/SUMMARY.md` collects the summaries.

```bash
python -m src.experiments.run_all --weights models/yolo26s_640/weights/best.pt     # E2–E5, about 1 hour on an M1
```

## Rules that apply to every experiment

1. **Decisions use validation data; descriptions use test data.**
   * E2 and E3 decide how the app runs the model (format, input size), so they use the **validation** split.
   * E4 and E5 only describe the final model, so they use the untouched **test** split.

   This keeps the test split from influencing any choice.
2. **Repeatable.**
   * Subsets are drawn with the fixed seed 42.
   * Every synthetic corruption has its own fixed seed.
   * Machine, OS, PyTorch and Ultralytics versions are stored with each result.
3. **No development-model numbers in `results/`.** The scripts refuse to write results from the 1-epoch development weights into `results/`. Those weights were used only to test the code; their outputs stayed in a scratch folder.
4. **Same metrics as Phase 3:**
   * mAP@0.5 and mAP@0.5:0.95 from the Ultralytics validator (confidence ≥ 0.001, NMS IoU 0.7);
   * per-class AP;
   * latency as the median over single images, batch 1.

   See [metrics_explained.md](metrics_explained.md).

## E1: YOLO26s vs YOLO11s

* **Question:** does the newer YOLO26s beat YOLO11s, trained the same way, on this data and on this Mac?
* **Method:**
  * Both models are trained on Kaggle with identical data, split, augmentation, input size (640), batch (32) and epochs (100). The only difference is the architecture.
  * Both are compared on the test split (Phase 3).
  * The training curves are compared with `compare_runs`.
  * Latency is measured with `benchmark`.
* **Run:** `python scripts/install_trained_model.py --model yolo26s`, then `--model yolo11s`. The comparison runs automatically once both are installed.
* **Limits:**
  * Each model is trained once (one seed). A small gap may be within run-to-run variation.
  * Report differences below about 0.01 mAP as "no clear difference".

## E2: model formats and precision ([`e2_formats.py`](../src/experiments/e2_formats.py))

* **Question:** how much accuracy is lost, and how much speed gained, by running the model in 16-bit or 8-bit precision, or through ONNX Runtime instead of PyTorch?
* **Variants:**

  | Variant | Format | Precision | Runs on |
  |---|---|---|---|
  | `pytorch_fp32_mps` (the app's default) | PyTorch | FP32 | Apple GPU (MPS) |
  | `pytorch_fp16_mps` | PyTorch | FP16 | Apple GPU (MPS) |
  | `pytorch_fp32_cpu` | PyTorch | FP32 | CPU |
  | `onnx_fp32_cpu` | ONNX Runtime | FP32 | CPU |
  | `onnx_int8_cpu` | ONNX Runtime | INT8 | CPU |

* **How INT8 is made:** static post-training quantisation, calibrated on 200 training images.
  * Only the convolutions of the backbone and neck are quantised.
  * The detection head stays in floating point. Its output tensor holds box coordinates (0–640) and class scores (0–1) together, so with one shared 8-bit scale every score rounds to zero. A first attempt that quantised everything scored 0 mAP for exactly this reason.
* **Data:** a validation subset of 1,000 images for accuracy; 200 single test images for latency.
* **Same input for every variant:** all variants are evaluated on square 640 × 640 letterboxed images. Exported ONNX models have a fixed input shape and cannot use Ultralytics' rectangular batches. A first run that let the PyTorch variants use rectangular batches made ONNX FP32 look 0.019 mAP worse, a difference caused by the preprocessing, not the format. That run was discarded.
* **Limits:**
  * **Core ML (Apple's own format, which can use the Neural Engine) could not be tested.** coremltools 9.0 does not support PyTorch 2.15, and the export fails. This is a limitation of the toolchain at the time of the experiment, not a measured result.
  * Latency depends on the machine. State "Apple M1, 8 GB" with every number.

## E3: input size at inference ([`e3_imgsz.py`](../src/experiments/e3_imgsz.py))

* **Question:** thin cracks (D00, D10) can be a few pixels wide and may vanish when a photo is shrunk to 640 px. Does running the same model at 800 or 960 px find more of them, and what does it cost in speed?
* **Method:**
  * The model trained at 640 px is evaluated at 480, 640, 800 and 960 px on the whole validation split.
  * Results are reported per class.
  * Latency is measured at each size.
* **Limits:**
  * This tests resolution **at inference only**. A model trained at 640 px has learned features at that scale, so larger inputs can also *lower* accuracy.
  * The stronger experiment, retraining at 960 px, needs about 2.2× the GPU time per epoch. It is listed under future work.

## E4: results per country ([`e4_country.py`](../src/experiments/e4_country.py))

* **Question:** is the model equally good on all five subsets (Japan, India, Czech, United States, China_MotorBike)?
* **Method:**
  * The test split is divided by country.
  * Each part is evaluated separately.
  * Instance counts per class are stored, because a country with only a handful of examples of a class gives an unreliable AP for that class.
* **Limits:** this describes performance; it does not explain it. Countries differ in camera, image size, road type and annotation habits all at once.

## E5: robustness to bad conditions ([`e5_robustness.py`](../src/experiments/e5_robustness.py))

* **Question:** how much accuracy is lost in conditions that are rare in RDD2022 but common in real inspections?
* **Method:**
  * Six synthetic corruptions, each at three strengths: low light, motion blur, fog, rain, heavy JPEG compression and sensor noise.
  * They are applied to a fixed 1,000-image test subset. `e5_examples.png` shows one image under each corruption.
  * The clean baseline goes through the same pipeline: images are re-saved at JPEG quality 95.
* **Limits:**
  * Synthetic corruptions are simplified models of real weather and cameras. They show the *direction and rough size* of the effect, not real-world accuracy.
  * Say "synthetic" every time these numbers are quoted.

## E6: counting accuracy on real video ([`e6_counting.py`](../src/experiments/e6_counting.py)), needs your own footage

* **Question:** the app counts each damage instance once by tracking it across frames. How close is that count to a person's count? How much better is it than adding up per-frame detections?
* **What it needs:** road videos you record yourself (phone on the windscreen, 1–3 minutes each), and your own count of each damage type in each video, made by watching it.
* **Run:**

  ```bash
  python -m src.experiments.e6_counting --weights models/yolo26s_640/weights/best.pt --video drive1.mp4 --manual D00=12 D10=4 D20=2 D40=7
  ```

  Run it once per video; rows accumulate in `results.csv`.
* **What it reports:** tracked counts for "seen in at least k frames" with k = 1, 3, 5 and 10. The app uses k = 3, so this also shows whether k = 3 is a good choice.
* **Limits:** a single person's count has its own errors. Two people counting the same video, and reporting their agreement, makes the reference stronger.

## Not run yet, and why

| ID | Experiment | What it needs |
|---|---|---|
| E3b | Retrain at 960 px | About 2.2× GPU time per epoch, so a full weekly Kaggle quota |
| E4b | Leave-one-country-out training: train on four countries, test on the fifth | Five extra training runs. With 30 epochs each that is about 8 GPU hours, over two weeks of quota. |
| E5b | Retrain with stronger photometric augmentation (brightness, blur, noise), then repeat E5 | One extra training run |
| E7 | Box-area severity proxy vs a hand-labelled severity (agreement as Cohen's κ) | About 200 detections labelled minor / moderate / severe by a person, using a written rubric |
| E8 | Field test on local roads with GPS | Your own drive with the phone app or a dashcam plus a GPS logger, then E6 and the map |

## Writing it up

* For each experiment, quote the question, the method in two or three sentences, the table from `summary.md`, the figure, and one paragraph on what the numbers mean *and* what they cannot show (the Limits above).
* Do not claim that an experiment is new in the literature unless a literature search has checked it.
* Compare only with numbers measured here, on this split. Published RDD2022 results use other splits, other countries or the challenge's hidden test set.
