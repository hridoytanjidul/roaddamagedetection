# Introduction

## Background

Roads deteriorate continuously. Traffic loads, water and temperature changes open cracks, and untreated cracks grow into potholes. Repairing damage early is far cheaper than rebuilding a road, but early repair requires knowing where the damage is. In many cities this knowledge still comes from inspectors who drive or walk the network and record what they see. That approach is slow and subjective, and it is rarely repeated often enough to keep the records current.

Two developments make automatic inspection practical. First, almost everyone now carries a camera with satellite positioning: a smartphone mounted behind a windscreen can record the road surface together with its position. Second, deep-learning object detectors can find and classify damage in such images in real time on ordinary computers. Public datasets of labelled road images from several countries now exist [@maeda2018; @arya2021; @arya2024rdd2022], so these detectors can be trained without a city first labelling thousands of its own images.

## Problem statement

A road authority needs more than a detector that scores well on a benchmark. It needs a tool that:

* accepts the material it already has (photos, dashcam videos, a live phone camera);
* reports *what* damage is present and *where* it is;
* counts each damaged spot once rather than once per video frame;
* produces maps and reports that maintenance staff can act on.

Two further problems are easy to overlook.

* **Inflated evaluation results.** Road-image datasets contain near-duplicate frames taken a moment apart. If such frames end up in both the training and the test set, the reported accuracy is inflated [@kapoor2023leakage].
* **Overstated location claims.** A camera image alone does not reveal where it was taken. Any location attached to a detection must come from a positioning device, and its limits must be stated honestly.

## Aim and objectives

The aim of this project is to build and evaluate a system that detects four types of road damage in images and video using deep learning, and places each detection on an interactive map using the GPS position of the capturing device.

The objectives are:

1. Prepare a training dataset from RDD2022 [@arya2024rdd2022; @rdd2022data] that is audited, free of near-duplicate leakage between its training, validation and test splits, and reproducible from a single script.
2. Train a current YOLO detector (YOLO26s [@jocher2026yolo26]) and a baseline (YOLO11s [@jocher2024yolo11]) for the four damage classes, and compare them on an untouched test split.
3. Evaluate the models with standard object-detection metrics: precision, recall, F1, mAP@0.5 and mAP@0.5:0.95. Report per-class results, a confusion matrix and the inference speed on a laptop.
4. Detect damage in photos, videos and a live camera stream, counting each damage instance once by tracking it across video frames [@zhang2022bytetrack].
5. Attach locations only from real positioning sources: photo EXIF GPS, the browser's GPS, a GPS track recorded alongside a video, or coordinates typed in by the user. Then show the results on a map with filters and a heatmap.
6. Deliver everything as a web application with a database, a dashboard, and CSV and PDF reports.
7. Study deployment trade-offs and robustness through a set of controlled experiments.

## Scope

* **Damage types:** the four RDD2022 target classes:
  * D00, longitudinal crack;
  * D10, transverse crack;
  * D20, alligator crack;
  * D40, pothole.

  Other RDD2022 labels, such as repairs and road markings, are excluded.
* **Data:** five RDD2022 subsets (Japan, India, the Czech Republic, the United States and China_MotorBike). Norway is excluded because its very wide images make thin cracks almost invisible at the model's input size. China_Drone is excluded because its aerial viewpoint does not match a vehicle camera.
* **Hardware:** training uses free cloud GPUs (Kaggle). The application runs on an Apple M1 laptop with 8 GB of memory, without a dedicated GPU server.
* **Location:** every stored position is the position of the *capturing device*. The system does not estimate the physical position of the damage itself, and does not attempt to infer location from image content.
* **Severity:** the system classifies the type of damage. It does not grade severity, which is left as future work.

## Contributions

This is an engineering project. Its contribution is an integrated, reproducible and openly documented system rather than a new detection algorithm:

* **A leakage-controlled dataset pipeline.** It covers selective download, audit, perceptual-hash de-duplication and a grouped, stratified split. Every number it produces is recorded in machine-readable reports.
* **A like-for-like comparison of two YOLO generations.** Both models are trained identically on the same split, with an explicit check of how much near-duplicates could inflate the test score.
* **A working web application.** It combines detection, tracking-based counting, honest geotagging (EXIF, browser GPS, GPX/NMEA track matching), mapping and reporting.
* **A set of reproducible experiments** on formats and precision, input size, per-country performance, robustness to synthetic bad conditions and counting accuracy, with their limitations stated.

## Organisation of the thesis

* **Chapter 2** reviews related work on road damage detection, object detection, tracking, evaluation and geotagging.
* **Chapter 3** describes the dataset and its preparation.
* **Chapter 4** presents the methodology: model choice, training, evaluation, counting and geolocation.
* **Chapter 5** describes the system design.
* **Chapter 6** covers implementation and testing.
* **Chapter 7** reports the results.
* **Chapter 8** discusses them, states the limitations and concludes.
