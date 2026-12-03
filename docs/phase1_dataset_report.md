# Phase 1 report — dataset preparation

Generated on 2026-11-22. Every number below comes from running the pipeline in `src/data_prep/`. The full tables are in `results/data_audit/` and the figures in `results/figures/data/`.

## 1. Acquisition

* **Source:** RDD2022 on figshare (DOI 10.6084/m9.figshare.21431547). It is one 13.26 GB zip that contains seven uncompressed country zips.
* **Download:** only the five selected country zips (2.49 GB) were fetched, using HTTP range requests. Each zip passed its CRC-32 check (`data/raw/RDD2022/download_manifest.json`).
* **Images kept:** only the labelled `train` folders, because RDD2022's `test` folders contain images without labels.

| Country | Labelled images |
|---|---|
| Japan | 10,506 |
| India | 7,706 |
| United_States | 4,805 |
| Czech | 2,829 |
| China_MotorBike | 1,977 |
| **Total** | **27,823** |

## 2. Audit (`audit_report.json`)

| Check | Result |
|---|---|
| Corrupt or unreadable images | 0 |
| Images without an XML / XMLs without an image | 0 / 0 |
| XML size ≠ real image size | 0 |
| Invalid boxes dropped (smaller than 2 px after clipping) | 1 |
| Boxes outside the image | 0 |
| Labels outside the 4 target classes (dropped, never re-mapped) | 15,933 |
| Images with no target damage ("background") | 8,889 (31.9 %) |

The dropped labels were:

| Label | Boxes |
|---|---|
| D44 | 5,057 |
| D50 | 3,581 |
| D43 | 793 |
| Repair | 277 |
| D01 | 179 |
| D11 | 45 |
| "D0w0" (a typo) | 1 |

Of the 8,889 background images, 6,472 had no objects at all and 2,417 had only non-target labels. They are concentrated in Czech (62 %) and India (58 %). The United States subset has none.

## 3. Near-duplicates and leakage (`dedup_report.json`)

* **Exact duplicates:** 1 set of byte-identical files; one copy was dropped.
* **Near-duplicates:** detected with a 64-bit perceptual hash (pHash).
* **Threshold choice:** the threshold was chosen from data, using pairs that cross countries as a stand-in for false matches.

| Threshold (Hamming distance) | Cross-country pairs | Largest group |
|---|---|---|
| 4 | 0 | 21 |
| **6 (chosen)** | **12** | **74** |
| 8 | 290 | 762 (mixes countries) |
| 10 | 2,471 | 6,577 |

* **Groups at threshold 6:** 2,341 images have at least one near-duplicate, giving 26,321 groups in total.
* **File numbering:** consecutive file numbers are *not* more alike than random pairs (median distance 30 for both). The numbering doesn't follow drive order, so grouping by ID ranges isn't needed.
* **Residual risk:** some true near-duplicates sit at distance 7–8, for example China_MotorBike_000078 and 001460. **Phase 3 check:** compare test mAP with and without the test images that have a training image within distance **8**. That flags 443 of 4,195 test images (10.6 %). Distance 10 would flag 32.7 %, mostly look-alike scenes, which would mostly change the country mix instead of isolating leakage.

## 4. Split (`split_report.json`, `split_summary.csv`)

The split uses StratifiedGroupKFold: 20 folds, giving 70/15/15. It is stratified by country plus the rarest class in each image, uses seed 42, and keeps every near-duplicate group within one split.

| Split | Images | % | Background | Boxes | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|---|---|
| train | 19,457 | 69.9 | 6,221 | 28,257 | 39.2 % | 21.6 % | 24.3 % | 14.9 % |
| val | 4,170 | 15.0 | 1,336 | 6,038 | 38.9 % | 22.2 % | 24.7 % | 14.2 % |
| test | 4,195 | 15.1 | 1,332 | 6,410 | 40.5 % | 21.6 % | 23.4 % | 14.6 % |

**Leakage check:** no validation or test image is within distance 6 of any training image. The minimum distance is 8 and the median is 12.

## 5. Dataset characteristics (`dataset_summary.md`)

* **Class balance:** D00 16,017 · D10 8,836 · D20 9,855 · D40 5,997 boxes. The largest class has 2.67 times the boxes of the smallest. The median damaged image has 2 boxes.
* **Countries differ a lot:**
  - India supplies 53 % of all potholes (3,187 of 5,997) but only 68 transverse cracks.
  - The United States has 135 potholes.

  Per-class results will therefore depend on the country mix. Experiment E4 (leave-one-country-out) measures this.
* **Box shape depends on the class (median height ÷ width):**

  | Class | Median height ÷ width | Shape |
  |---|---|---|
  | D00 longitudinal crack | 1.62 | tall |
  | D10 transverse crack | 0.19 | flat |
  | D20 alligator crack | 0.71 | |
  | D40 pothole | 0.61 | |

  Orientation is what separates D00 from D10. This is the evidence for **disabling rotation augmentation**.
* **Box size (median √(box area ÷ image area)):**

  | Class | Median size | ≈ pixels at 640 px input |
  |---|---|---|
  | D40 pothole | 7.7 % | 49 px |
  | D10 transverse crack | 10.5 % | — |
  | D00 longitudinal crack | 13.5 % | — |
  | D20 alligator crack | 29.7 % | — |

  Potholes are the smallest objects. Experiment E3 (640 vs 960 input size) tests whether higher resolution helps.
* **Image sizes:** 512–1080 px squares, so no offline resizing is needed. Ultralytics letterboxes images to the input size during training.
* **Where damage appears:** box centres concentrate in the lower half of the frame, where the road is.

## 6. Observations and limitations

* **US images:** the United States images carry a "Google" watermark, so they appear to be Street View imagery. That is a different viewpoint and capture method from the dashcam and phone images. Check the RDD2022 paper's data-collection section before redistributing that subset.
* **Label noise:** some boxes look loose, or sit on road markings. RDD2022 annotations are noisy, which puts a ceiling on achievable mAP. This must be stated in the thesis.
* **Background share:** 31.9 % of images are backgrounds, against Ultralytics' usual advice of 0–10 %. **Decision deferred to Phase 2:** keep them all (fewer false positives) or subsample backgrounds in *train only*. Validation and test keep their natural mix either way.

## 7. Output

* **Dataset:** `data/processed/rdd2022_yolo/` (27,822 images, 40,705 boxes, Ultralytics scan: 0 corrupt). It contains `data.yaml` and `dataset_card.md`, and the image files are hard links into `data/raw` (no duplicate copies).
* **Reproduce:** `bash scripts/prepare_data.sh`. Exact package versions are in `requirements-lock.txt`.
