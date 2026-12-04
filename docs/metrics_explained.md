# How to read the evaluation metrics

This explains what `python -m src.evaluation.evaluate_yolo` reports and how to read each number. It's written for the thesis (Chapter 6) and for the viva.

## 1. When does a prediction count as correct?

A predicted box is a **true positive (TP)** when **both** of these hold:

1. it has the **same class** as a ground-truth box, and
2. it **overlaps** that box enough. Overlap is measured by **IoU** (Intersection over Union):

```
IoU = (area where the two boxes overlap) / (area covered by either box)
```

IoU is 0 when the boxes don't touch and 1 when they are identical. "@0.5" means IoU ≥ 0.5 is required.

The other outcomes:

* **False positive (FP):** a predicted box with no matching damage, e.g. a shadow detected as a crack.
* **False negative (FN):** real damage that the model missed.
* **True negative:** there is no "true negative box" in object detection, which is why plain *accuracy* isn't used for boxes (see §4).

## 2. The numbers

| Metric | Formula / meaning | Intuition for road damage |
|---|---|---|
| **Precision (P)** | TP / (TP + FP) | "When it says *pothole*, how often is it right?" High P = few false alarms. |
| **Recall (R)** | TP / (TP + FN) | "Of all real potholes, how many did it find?" High R = little damage missed. |
| **F1** | 2·P·R / (P + R) | One number balancing P and R. It's low if either one is low. |
| **AP** (Average Precision, per class) | Area under the precision–recall curve as the confidence threshold sweeps from 1 to 0 | Quality of one class across *all* thresholds. |
| **mAP@0.5** | Mean of the 4 class APs, with IoU ≥ 0.5 required | The most common headline number. A box only needs to roughly cover the damage. |
| **mAP@0.5:0.95** | Mean AP over IoU thresholds 0.50, 0.55, …, 0.95 | Stricter: rewards boxes that fit tightly. Always lower than mAP@0.5. This is the COCO standard and what we use to pick the best epoch and model. |
| **AP75** | AP at IoU ≥ 0.75 | How precise the box edges are. |

**Which threshold do P, R and F1 use?** Ultralytics reports them at the confidence threshold that maximises mean F1 over the classes. That threshold is reported as `f1_optimal_confidence`, and it's a good default `--conf` for the app.

**Why do the classes score differently?** Two things pull in opposite directions. Long thin cracks have fuzzy start and end points, so two annotators would draw different boxes for the same crack and even a good prediction can have a low IoU. Potholes, on the other hand, are the smallest and least frequent objects in this dataset. On the test split the pothole class scored lowest (see Chapter 7 of the thesis), so object size and frequency mattered more than boundary fuzziness here. This reflects the data as well as the model.

## 3. Curves and plots

| File | How to read it |
|---|---|
| `BoxPR_curve.png` | Precision (y) against recall (x), one line per class. The closer a line reaches the top-right corner, the better. The area under each line is that class's AP. |
| `BoxF1_curve.png` | F1 against confidence threshold. The peak shows the best threshold, and a flat top means the model isn't sensitive to the exact choice. |
| `BoxP_curve.png`, `BoxR_curve.png` | Raising the confidence threshold increases precision and decreases recall. Use these to choose a threshold for a specific use. For example, a city maintenance survey may prefer high recall. |
| `confusion_matrix.png` / `confusion_matrix.csv` | Rows = **predicted** class, columns = **true** class, plus a *background* row and column (see below). Counted at the app's confidence threshold (0.25 by default) with one-to-one matching at IoU > 0.5, in a separate pass from the mAP calculation. |
| `confusion_matrix_normalized.png` | The same matrix with each column divided by its total. The diagonal is per-class recall. |

**Reading the confusion matrix:**
* Diagonal cells are correct detections.
* **Off-diagonal cells are confusions.** For example, D00 predicted where the truth is D10 means a longitudinal crack was mistaken for a transverse one.
* **Background row:** the damage was missed.
* **Background column:** a false alarm.

## 4. Accuracy, and the image-level metrics

Accuracy needs true negatives, which don't exist for boxes. We therefore report accuracy at the **image level**, which also matches how the app marks a road section as "damaged":

| | Image really has damage | Image has no damage |
|---|---|---|
| **Model finds ≥ 1 box** | TP | FP |
| **Model finds nothing** | FN | TN |

* **Accuracy** = (TP + TN) / all images
* **Specificity** = TN / (TN + FP), the share of undamaged images correctly left alone

These are computed at a fixed `--conf` (default 0.25) and saved in `image_level.json`.

## 5. Leakage check

`leakage_check.json` compares mAP on **all** test images with mAP on only the test images that have **no** near-duplicate in the training set (perceptual-hash distance > 8).

* If the two are close, near-duplicate leakage didn't inflate the score.
* If the "all images" score is clearly higher, report the clean score as the main result and discuss the gap.

## 6. Speed (`benchmark_*.json`)

* **Latency (ms):** time for one image from start to finish (pre-processing, network and post-processing).
* **FPS** = 1000 / median latency.
* **Parameters** and **GFLOPs** describe model size and compute cost.

Always say *which machine* the speed was measured on (e.g. "Apple M1, MPS"). Speed on another machine will differ.

## 7. What counts as "good"?

Don't compare your numbers with papers that use a different split, different countries or a different metric. Compare models **on the same split, with the same settings**, which is what `compare_runs.py` does. The RDD2022 challenge leaderboards report F1, and use the organisers' hidden test set, so those numbers are **not** directly comparable with ours.
