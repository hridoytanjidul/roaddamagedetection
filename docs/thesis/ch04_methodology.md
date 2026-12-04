# Methodology

## Overview

The method has four stages:

1. Prepare a leakage-controlled dataset (Chapter 3).
2. Train two YOLO detectors under identical conditions on cloud GPUs.
3. Evaluate both once on the untouched test split.
4. Deploy the chosen model in an application that adds tracking-based counting and device-based geolocation.

A set of experiments then studies deployment trade-offs and robustness.

## Model selection

* **Primary model: YOLO26s** [@jocher2026yolo26], the newest Ultralytics model family at the start of the project. It produces its detections end-to-end, without the non-maximum-suppression step of earlier versions.
* **Baseline: YOLO11s** [@jocher2024yolo11], the previous generation, trained the same way.

The small ("s") size was chosen for both because the application must run in real time on a laptop without a dedicated GPU. Larger variants would be more accurate but too slow for live use on the target hardware.

Both models start from weights pre-trained on the COCO dataset [@lin2014coco] and are fine-tuned on the road damage data. The final model for the application is chosen by validation mAP@0.5:0.95 and measured laptop latency, never by test results.

Ultralytics YOLO is licensed under AGPL-3.0, so any distribution of this system, including offering it as a network service, must follow the AGPL-3.0 terms.

## Training configuration

Training ran on Kaggle notebooks with two NVIDIA Tesla T4 GPUs, using PyTorch [@paszke2019pytorch] through Ultralytics 8.4.216 (@tbl:train). Both models used the same settings, the same data and the same random seed. The only difference is the architecture.

Table: Training settings, identical for both models. {#tbl:train}

| Setting | Value |
|---|---|
| Input size | 640 × 640 pixels |
| Epochs (maximum) | 100, early stopping after 20 epochs without improvement |
| Batch size | 32 in total (16 per GPU) |
| Optimiser | Ultralytics "auto" selection |
| Mixed precision | on (AMP) |
| Seed / determinism | 42 / deterministic mode on |
| Initial weights | COCO pre-trained |
| Best epoch | highest validation mAP@0.5:0.95 (the Ultralytics 8.4 fitness score) |

**Choosing the epoch count.** Before the full runs, a one-epoch speed test of each model measured the time per epoch on the 2 × T4 machine:

* YOLO26s: 197.5 s;
* YOLO11s: 185.0 s.

That speed would allow about 190 epochs within Kaggle's session limit. The training budget was set to 100 epochs, with early stopping to end training sooner if validation accuracy stops improving.

**Getting the data onto Kaggle.** The prepared dataset was uploaded to Kaggle as a private dataset. The first attempt downloaded the images inside the notebook from figshare, but that request was refused (HTTP 403) from Kaggle's servers. A verification step confirmed that the uploaded copy matched the split exactly before training started.

## Data augmentation

Augmentation is applied online, to training images only (@tbl:aug). The policy follows the data analysis in Chapter 3:

* **No rotation and no vertical flip.** Rotating a longitudinal crack by 90° turns it into a transverse crack, so rotation would corrupt the labels. A road never appears above the sky, so vertical flips would create impossible images.
* **Small hue change.** Asphalt is grey, so hue shifts stay small.
* **Scale and translation.** These simulate damage seen from different distances.
* **Mosaic** [@bochkovskiy2020]. Combining four images adds objects and context to each batch. It is switched off for the final 10 epochs of the 100-epoch budget so the model finishes training on realistic single images. A run that stops early, before epoch 91, never reaches that phase (Chapter 7).
* **No MixUp or CutMix.** Blending road scenes produces unrealistic images, so both are off.

Table: Augmentation policy (configs/augmentation.yaml). {#tbl:aug}

| Augmentation | Setting | Reason |
|---|---|---|
| Hue / saturation / brightness | 0.015 / 0.7 / 0.4 | lighting and camera variation |
| Horizontal flip | 50 % | keeps crack orientation |
| Vertical flip | off | the road is never above the sky |
| Rotation / shear / perspective | off | rotation swaps D00 and D10 |
| Translation / scale | ±10 % / ±50 % | position and distance variation |
| Mosaic | on, off for the last 10 epochs | more context per batch |
| MixUp / CutMix | off | unrealistic blended scenes |

![Examples of augmented training images.](../../results/figures/data/augmentation_preview.png){#fig:aug}

## Evaluation protocol

The test split is used **once per final model**. All development decisions use the validation split.

### Object-level metrics

The Ultralytics validator is run with a confidence threshold of 0.001 and an NMS IoU of 0.7. It reports:

* precision, recall and F1;
* mAP@0.5 [@everingham2010] and mAP@0.5:0.95 [@lin2014coco];
* AP@0.75;
* per-class AP;
* a confusion matrix.

Precision, recall and F1 are reported at the confidence threshold that maximises the mean F1 over the four classes. That threshold is also recommended as the application's default.

### Image-level metrics

"Accuracy" is not defined for bounding boxes, because there are no true-negative boxes. The image-level decision *does this image contain road damage?* does have true negatives. It is evaluated at a confidence of 0.25 and reported as accuracy, precision, recall, F1 and specificity. This matches how a road section would be flagged in practice.

### Leakage sensitivity

mAP is computed twice:

* on all test images;
* on only the test images whose nearest training image is more than 8 hash bits away.

A large gap between the two would indicate that remaining near-duplicates inflate the score.

### Speed

Latency is measured on the Apple M1 laptop on the GPU (Metal Performance Shaders, MPS) and on the CPU. It is the median over 200 single test images at 640 pixels, including pre- and post-processing.

## Counting damage in video

Each video frame is processed with detection followed by ByteTrack association [@zhang2022bytetrack], which gives every physical damage instance a track identity. A track is counted **once**, under two rules:

* **Minimum hits.** It must appear in at least three frames. This removes one- or two-frame flickers, which are usually false alarms.
* **Majority vote.** Its class is the class it was assigned most often. A crack that flickers between D00 and D10 is still counted once.

For each counted instance the system stores the first and last frame in which it was seen, its best confidence and the number of frames it appeared in. Live camera sessions use the same procedure on frames sent from the browser.

## Geolocation

### Principle

A camera image does not reveal where it was taken. The system never estimates a location from pixels. A detection receives a position only from a positioning source, and that position is the position of the **capturing device**. A pothole two metres ahead of the car is recorded at the car's position, and the stated accuracy is that of the device's GPS (typically several metres outdoors).

### Sources

* **Photos.** The camera position is read from the photo's EXIF GPS tags: latitude and longitude as degrees, minutes and seconds with hemisphere references, converted to decimal degrees. A position of exactly (0, 0), which some apps write when they have no fix, is treated as missing.
* **Live camera.** The browser's geolocation interface supplies positions with an accuracy estimate. A position is attached to a newly counted instance only if it arrived within the last 30 seconds, so a lost signal cannot tag new damage with an old position.
* **Videos with a GPS track.** A GPX [@gpx11] or NMEA 0183 RMC [@nmea0183] track recorded during filming is matched to the video by time. The video's start time is read from the MP4 file's movie header, or typed in when the file has none, with an optional clock offset. The time of an instance is the start time plus the time of the **last** frame in which it was seen. At that moment the camera is closest to the damage, just before driving past it. The position at that time is linearly interpolated between the two surrounding track points. No position is stored if the time lies outside the track or inside a gap of more than 30 seconds between track points.
* **Manual entry.** Coordinates typed in by the user are stored and labelled as typed in.

Without any of these, the location stays empty. The detection appears in reports but not on the map.

### Merging repeat sightings

The same pothole may be photographed several times or passed on different drives. On the map, detections of the **same class** can optionally be merged into one damaged site when they lie within a chosen radius, using haversine distance [@sinnott1984haversine]. Merging is greedy: the strongest detections come first, and each detection joins the nearest existing site within the radius or starts a new one.

The default radius of 10 m reflects typical phone GPS accuracy. A larger radius would merge distinct potholes on the same stretch of road.

## Experiments

Beyond the main evaluation, a set of experiments studies questions that matter for deployment (@tbl:experiments).

* **Decisions on validation data.** Experiments that inform a deployment decision (E2, E3) use the validation split.
* **Descriptions on test data.** Experiments that only describe the final model (E4, E5) use the test split.

Table: Experiments. {#tbl:experiments}

| ID | Question | Data |
|---|---|---|
| E1 | Does YOLO26s outperform YOLO11s under identical training? | Test split |
| E2 | Accuracy and speed of FP32, FP16, ONNX and INT8 versions of the model on the laptop | Validation, 1,000 images |
| E3 | Does a larger input size at inference (480–960 px) help thin cracks, and at what cost? | Validation split |
| E4 | How does accuracy vary between countries? | Test split, per country |
| E5 | How much accuracy is lost under synthetic darkness, motion blur, fog, rain, JPEG compression and noise? | Test, 1,000 images |
| E6 | How close are tracked counts to a person's counts on real videos? | Own videos |

### E2: formats and precision

* **INT8 quantisation** [@jacob2018quant] is static and post-training, calibrated on 200 training images, and executed with ONNX Runtime [@onnxruntime].
* **What stays in floating point:** the detection head. Its single output tensor holds box coordinates (0–640) and class scores (0–1) together, so one 8-bit scale would round every score to zero.

### E5: robustness

E5 follows the common-corruption methodology of [@hendrycks2019], with three strengths per corruption. Every corruption uses a fixed random seed per image, so runs are repeatable.
