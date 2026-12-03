# Dataset and preparation

This chapter describes how the training data was obtained, checked, de-duplicated, split and converted. Every number comes from running the pipeline in `src/data_prep/` (`bash scripts/prepare_data.sh`). The machine-readable records are in `results/data_audit/`.

![The data preparation pipeline. Each step reads the previous step's output and writes a report.](figures/fig_data_pipeline.png){#fig:pipeline}

## Source and licence

RDD2022 is distributed on figshare as one 13.26 GB archive [@rdd2022data] and described in [@arya2024rdd2022]. The figshare record lists the licence as CC BY 4.0, while the authors' repository states CC BY-SA 4.0 for the images. This project follows the stricter of the two, CC BY-SA 4.0.

* **Selective download.** The archive contains seven uncompressed country archives, so only the five selected subsets were downloaded, using HTTP range requests (2.49 GB). Each passed its CRC-32 integrity check.
* **Labelled images only.** The official RDD2022 test folders contain images without labels, so only the labelled training folders were used. The project's own validation and test splits are drawn from them.

Table: Labelled images per subset. {#tbl:countries}

| Subset | Labelled images |
|---|---|
| Japan | 10,506 |
| India | 7,706 |
| United States | 4,805 |
| Czech Republic | 2,829 |
| China_MotorBike | 1,977 |
| **Total** | **27,823** |

## Audit

Every image and annotation was checked before use (@tbl:audit).

* **Annotation format.** Annotations are PASCAL VOC XML files.
* **Box cleaning.** Boxes were clipped to the image, and boxes smaller than 2 pixels after clipping were removed.
* **Non-target labels.** Labels outside the four target classes were dropped, never re-mapped to a target class.

Table: Audit results. {#tbl:audit}

| Check | Result |
|---|---|
| Corrupt or unreadable images | 0 |
| Images without annotation / annotations without image | 0 / 0 |
| Annotation size different from the real image size | 0 |
| Invalid boxes removed | 1 |
| Labels outside the four target classes (dropped) | 15,933 |
| Images with no target damage ("background") | 8,889 (31.9 %) |

**What was dropped.** The dropped labels were mostly:

* D44 (5,057);
* D50 (3,581);
* D43 (793);
* repairs (277);
* a few rare or misspelled codes.

**Background images.** Of the 8,889 background images, 6,472 had no objects at all and 2,417 had only non-target labels. They are concentrated in the Czech (62 %) and Indian (58 %) subsets; the United States subset has none.

**Decision: keep the backgrounds.** All background images were kept. They teach the model what undamaged road looks like, which reduces false alarms in the application.

## Near-duplicate detection

### Exact duplicates

One pair of byte-identical files was found, and one copy was removed. This leaves 27,822 images.

### Near-duplicates

Near-duplicates were found with a 64-bit DCT-based perceptual hash [@zauner2010phash]. Two images whose hashes differ in at most *t* bits are linked, and linked images form groups (union–find).

The threshold *t* was chosen from the data. Pairs of images from *different countries* cannot be genuine duplicates, so they serve as a measure of false matches (@tbl:dedup). At *t* = 6 only 12 cross-country pairs appear. At *t* = 8 the count rises to 290, and the largest group mixes countries. The threshold *t* = 6 was therefore chosen. It places 2,341 images in near-duplicate groups, giving 26,321 groups in total.

Table: Choosing the near-duplicate threshold. {#tbl:dedup}

| Threshold (bits) | Cross-country pairs | Largest group |
|---|---|---|
| 4 | 0 | 21 |
| **6 (chosen)** | **12** | **74** |
| 8 | 290 | 762 |
| 10 | 2,471 | 6,577 |

![Examples of image pairs at increasing hash distance. Small distances are true near-duplicates; larger ones are merely similar scenes.](../../results/figures/data/dedup_pair_examples.png){#fig:dedup}

### Residual risk

Some true near-duplicates lie at distance 7–8, just above the threshold. To measure their possible effect, the evaluation (Chapter 4) also reports test accuracy without the test images that have a training image within distance 8. That rule flags 443 of the 4,195 test images (10.6 %).

## Leakage-safe split

The images were split 70 / 15 / 15 into training, validation and test sets using `StratifiedGroupKFold` with 20 folds and seed 42 [@pedregosa2011sklearn].

* **Grouping:** a near-duplicate group never crosses a split boundary.
* **Stratification:** by country combined with the rarest damage class in each image, so every split has a similar country and class mix (@tbl:split).

After splitting, no validation or test image is within hash distance 6 of any training image. The minimum distance is 8 and the median is 12.

Table: The final split. Class shares are percentages of the boxes in that split. {#tbl:split}

| Split | Images | Background | Boxes | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|---|
| Train | 19,457 | 6,221 | 28,257 | 39.2 % | 21.6 % | 24.3 % | 14.9 % |
| Validation | 4,170 | 1,336 | 6,038 | 38.9 % | 22.2 % | 24.7 % | 14.2 % |
| Test | 4,195 | 1,332 | 6,410 | 40.5 % | 21.6 % | 23.4 % | 14.6 % |

![Class balance across the three splits.](../../results/figures/data/split_class_balance.png){#fig:splitbalance}

## Dataset characteristics

### Class balance

The final dataset has 40,705 boxes:

* D00: 16,017;
* D10: 8,836;
* D20: 9,855;
* D40: 5,997.

The largest class has 2.67 times as many boxes as the smallest (@fig:classes).

### Countries differ strongly (@fig:countries)

* India supplies 53 % of all potholes (3,187 of 5,997) but only 68 transverse cracks.
* The United States subset has 135 potholes.

Per-class results therefore depend on the country mix, which experiment E4 examines.

![Number of boxes per damage class.](../../results/figures/data/class_distribution.png){#fig:classes}

![Damage classes per country.](../../results/figures/data/class_by_country.png){#fig:countries}

### Box shape and size (@fig:geometry)

**Shape.** The median box height-to-width ratio differs sharply by class:

| Class | Median height ÷ width |
|---|---|
| Longitudinal cracks (D00) | 1.62 |
| Alligator cracks (D20) | 0.71 |
| Potholes (D40) | 0.61 |
| Transverse cracks (D10) | 0.19 |

Orientation is what separates D00 from D10. This is why rotation augmentation is disabled (Chapter 4).

**Size.** Potholes are the smallest objects. Their median box side is 7.7 % of the image side, about 49 pixels at the model's 640-pixel input. Experiment E3 studies whether a larger input helps.

![Box geometry by class: aspect ratio and relative size.](../../results/figures/data/box_geometry.png){#fig:geometry}

### Image sizes and position

* Image sizes range from 512 to 1080 pixels square, so no offline resizing was needed.
* Box centres concentrate in the lower half of the frame, where the road surface is.

![Sample training images with their ground-truth boxes.](../../results/figures/data/samples_overview.png){#fig:samples}

## Conversion to YOLO format

* **Labels.** VOC boxes were converted to the normalised YOLO format: one text file per image, with class, centre x, centre y, width and height.
* **Images.** Images are hard links to the downloaded originals, so no copies are stored.
* **Verification.** A verification step (`src/data_prep/verify.py`) recounts images and boxes per split and stops on any mismatch. The same check was run on Kaggle before training to confirm that the cloud copy of the dataset was identical.

## Observations and limitations of the data

* **Watermarked US images.** The United States images carry a "Google" watermark, which suggests a different capture method and viewpoint from the smartphone images of the other subsets.
* **Label noise.** Some boxes are loose, and some mark road markings or joints rather than damage. Noisy labels put a ceiling on the achievable mAP, especially at strict IoU thresholds.
* **Background share.** 31.9 % of images are backgrounds, more than usually recommended for detector training. They were kept (see above); the effect of subsampling them is left as future work.
