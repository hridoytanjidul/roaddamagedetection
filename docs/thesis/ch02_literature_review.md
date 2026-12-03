# Literature review

## From crack classification to damage detection

Early deep-learning work on road surfaces treated damage as an image-*classification* problem.

* **Patch classification.** Zhang *et al.* trained a convolutional neural network to decide whether small image patches contain a crack. They evaluated it on 500 photographs (3264 × 2448 pixels) taken with a low-cost smartphone, and reported better results than methods based on hand-crafted features [@zhang2016crack]. Patch classification shows that a network can recognise cracks, but it does not say which type of damage is present or where exactly it is in a full road scene.
* **Object detection on smartphone images.** Maeda *et al.* reframed the task as object detection on whole images taken by a smartphone mounted in a car. They trained deep detectors to draw a box around each damage instance and classify its type. They released their dataset and a smartphone application publicly, with the images under a Creative Commons Attribution-ShareAlike 4.0 licence [@maeda2018]. This made the problem reproducible and started a series of public datasets and challenges.
* **Several countries.** Arya *et al.* extended the data to a heterogeneous dataset of 26,620 smartphone images from India, Japan and the Czech Republic. They studied how detectors trained in one country transfer to others [@arya2021]. Part of that dataset was used for the Global Road Damage Detection Challenge 2020, whose best solutions are summarised in [@arya2020grddc].
* **RDD2022.** The follow-up Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022) was held with the IEEE International Conference on Big Data 2022 [@arya2022crddc]. Its dataset, RDD2022, contains 47,420 road images from Japan, India, the Czech Republic, Norway, the United States and China. More than 55,000 damage instances are labelled in four types: longitudinal cracks, transverse cracks, alligator cracks and potholes [@arya2024rdd2022; @rdd2022data]. RDD2022 is the dataset used in this project.

Two features of this line of work matter for the present project.

1. **The challenge test sets are not public.** The official RDD2022 test images come without labels. Results in challenge papers therefore cannot be reproduced exactly, and numbers measured on a different split are not directly comparable with them.
2. **Annotation conventions differ between countries.** The data comes from different countries, cameras and annotators, so a model's accuracy depends on the country mix of the data it is tested on.

## One-stage object detectors

### YOLO

The YOLO (*You Only Look Once*) family treats detection as a single regression problem. One network pass over the image predicts bounding boxes and class probabilities together, which allowed real-time detection: the original model ran at 45 frames per second [@redmon2016]. Later versions kept this one-stage design and improved the backbone, the training recipe and the data augmentation. Mosaic augmentation is one example: it stitches four training images into one, so each batch shows more objects and contexts. It was among the techniques evaluated for YOLOv4 [@bochkovskiy2020], and the same augmentation is used in this project.

### YOLO11 and YOLO26

The Ultralytics library provides the YOLO versions used here.

* **YOLO11** is distributed as open-source software under the AGPL-3.0 licence, without a formal research paper. Ultralytics asks users to cite the software itself [@jocher2024yolo11].
* **YOLO26** is presented by its authors as a unified, real-time, *end-to-end* model family [@jocher2026yolo26]. In the Ultralytics implementation used in this project (version 8.4.216), YOLO26 produces its final set of detections directly, without the non-maximum-suppression post-processing step that earlier YOLO versions need to remove duplicate boxes.

This project compares the two under identical training conditions rather than relying on published benchmark numbers, which were measured on other data.

## Evaluating detectors

Detection quality is measured by matching predicted boxes to ground-truth boxes of the same class. The match uses intersection over union (IoU): the overlap between two boxes divided by the area of their union.

* **AP.** The PASCAL VOC challenge established average precision (AP), the area under the precision–recall curve, at an IoU threshold of 0.5 as a standard measure [@everingham2010].
* **AP@[0.50:0.95].** The COCO benchmark averages AP over IoU thresholds from 0.50 to 0.95, which rewards boxes that fit tightly [@lin2014coco].

This project reports both: mAP@0.5 and mAP@0.5:0.95, each averaged over the four classes. Precision, recall and F1 are reported at a single confidence threshold. Because the boxes of long, thin cracks have uncertain start and end points, mAP@0.5:0.95 is expected to be harder to achieve for cracks than for potholes.

## Counting with multi-object tracking

A detector that runs on every frame of a video reports the same pothole many times. Counting distinct damage instances therefore needs a tracker, which links detections across frames into tracks with stable identities. ByteTrack associates *every* detection box with existing tracks, including low-confidence boxes that earlier trackers discarded. This helps it keep objects through brief occlusions and blur [@zhang2022bytetrack]. This project uses ByteTrack, as integrated in the Ultralytics library, and counts a track once it has been seen in a minimum number of frames.

## Data leakage and near-duplicates

Kapoor and Narayanan show that *leakage*, meaning information from the evaluation data reaching the model during development, is a widespread cause of over-optimistic and irreproducible results in machine-learning-based research [@kapoor2023leakage].

Road-image datasets are prone to one specific form of leakage. Consecutive frames from the same drive look almost identical, so a random split can place near-copies in training and test. Perceptual image hashes detect such near-duplicates. A DCT-based perceptual hash is among the functions benchmarked by Zauner [@zauner2010phash]. This project uses such a hash to group near-duplicates, and keeps each group inside one split by applying a grouped, stratified cross-validation splitter [@pedregosa2011sklearn].

## Efficient and robust deployment

### Quantisation

Running a detector on a laptop or phone favours smaller numeric formats. Jacob *et al.* describe quantisation of weights and activations to 8-bit integers. It allows integer-only inference and reduces model memory by close to four times, with little loss of accuracy when done carefully [@jacob2018quant]. Exported models can be executed by general-purpose runtimes such as ONNX Runtime [@onnxruntime].

### Robustness

Models trained on clear daytime images may fail in darkness, rain or blur. Hendrycks and Dietterich introduced benchmarks that measure accuracy under common, synthetic image corruptions applied at several severities [@hendrycks2019]. This project applies the same idea to road damage detection, with corruptions chosen for road inspection (Chapter 4).

## Geotagging

* **Photos.** Phones record the position of the camera in each photo's EXIF metadata.
* **Video.** Videos do not carry a position per frame. A GPS track recorded at the same time can be matched to the video by time.
* **Track formats.** Common track formats are GPX, an XML schema with WGS84 coordinates and timestamps [@gpx11], and the NMEA 0183 sentences produced by GPS receivers [@nmea0183].
* **Distances.** Distances between positions are computed with the haversine formula for great-circle distance [@sinnott1984haversine].
* **Maps.** The interactive map uses Leaflet [@agafonkin_leaflet] with OpenStreetMap tiles [@osm].

## Summary

The reviewed work provides the building blocks: public multi-country road damage data, fast one-stage detectors, standard metrics, tracking for counting, and methods for quantisation and robustness testing. This project combines them into one system and adds safeguards that matter in practice:

* a split that controls near-duplicate leakage;
* identical training conditions for the models being compared;
* locations that come only from real positioning data.

It does not claim a new detection algorithm. Its results are measured on its own leakage-controlled split, and are not compared directly with challenge numbers obtained on other test sets.
