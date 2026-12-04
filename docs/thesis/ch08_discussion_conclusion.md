# Discussion and conclusion

## Discussion of the results

### Overall accuracy of the deployed model

On the 4,195 test images, YOLO26s reached:

* precision 0.669, recall 0.580 and F1 0.622, at its F1-optimal confidence of 0.29;
* mAP@0.5 of 0.632 and mAP@0.5:0.95 of 0.328.

Precision is clearly higher than recall. At the chosen threshold the model misses damage more often than it reports damage that is not there. For a road survey this is the less harmful error in one sense, because staff are not sent to non-existent damage. In another sense it matters more: about four in ten damage instances are not reported at this threshold. A survey that must not miss damage can lower the confidence threshold and accept more false alarms; the precision–recall curves in Chapter 7 show that trade-off.

The validation mAP@0.5:0.95 at the selected epoch (0.331) and the test value (0.328) are almost identical. Choosing the best epoch on the validation split therefore did not overfit it in a way that the test split exposes.

### Near-duplicate leakage

Removing the 443 test images that have a training image within hash distance 8 changed the test mAP@0.5:0.95 from 0.3277 to 0.3265, a difference of 0.0012. Near-duplicates that the grouped split could not catch did not measurably inflate the result. The grouped split had already kept every test image more than 6 hash bits away from all training images (Chapter 3), so this check measured only the remaining, borderline similarity, and found it harmless.

### Differences between damage types

The per-class results did not follow the expectation stated in Chapter 2.

* **Expected:** long, thin cracks would be hardest at strict IoU thresholds, because their start and end points are ambiguous.
* **Observed:** alligator cracks (AP@0.5 0.691) and longitudinal cracks (0.687) were detected best, transverse cracks were lower (0.620), and **potholes were the weakest class** (AP@0.5 0.532, AP@0.5:0.95 0.239, recall 0.456).

Several properties of the data, documented in Chapter 3, are consistent with this, although none of them is proven here to be the cause:

* potholes are the smallest objects, with a median size of about 49 pixels at the 640-pixel input;
* they are the least frequent class (about 15 % of the training boxes);
* more than half of them come from a single subset (India).

Experiments E3 (larger input size) and E4 (results per country) test the first and third explanations directly.

The gap between AP@0.5 (0.632) and AP@0.75 (0.294) shows that boxes are usually placed roughly right but rarely tightly. Loose and inconsistent annotation boundaries in RDD2022 (Chapter 3) limit how tight a box can be judged correct, so part of this gap reflects the labels rather than the model.

### YOLO26s compared with YOLO11s (E1)

The two models were trained identically, so the comparison isolates the architecture.

* **Accuracy.** YOLO26s scored higher on validation (mAP@0.5:0.95 0.331 against 0.322), which is the basis on which it was chosen, and the test split confirmed the direction (0.328 against 0.319). It was ahead on every damage type in AP@0.5:0.95, but only by 0.004 to 0.014; at the looser AP@0.5, YOLO11s was slightly better on potholes (0.538 against 0.532). With one training run per model, a difference of this size is a consistent but modest advantage, not proof that one architecture is better on this task.
* **Precision and recall.** At their own F1-optimal confidences, YOLO26s was more precise (0.669 against 0.630) and YOLO11s found slightly more damage (recall 0.591 against 0.580). Part of this reflects the different thresholds (0.29 and 0.24) rather than a different ability.
* **Training.** YOLO26s needed more time per epoch on the 2 × T4 machine (median 227 s against 198 s) but stopped early after 81 epochs, so the runs took a similar time in total (5.9 and 5.8 hours). Because it stopped before epoch 91, YOLO26s never trained through the final mosaic-free epochs that YOLO11s completed. Whether those epochs would have changed its result is not known.

### Speed on the laptop

On the Apple M1 GPU, both models processed one 640-pixel image in about 40 ms (YOLO26s 41.6 ms, 24.0 frames per second; YOLO11s 40.2 ms, 24.9 frames per second), including pre- and post-processing. On the CPU alone they needed 88.1 ms and 87.2 ms (about 11 frames per second).

* **Real time is achieved on the GPU.** Both models exceed the 15 frames per second set as the requirement for live use (Chapter 5). On the CPU alone they do not.
* **No speed gain from removing NMS.** YOLO26s avoids the non-maximum-suppression step, but it is also slightly larger (9.95 M against 9.43 M parameters, 22.8 against 21.7 GFLOPs). On this laptop the two effects cancelled out, and YOLO11s was 1.4 ms faster per image, a difference too small to matter in use.

YOLO26s was therefore kept as the application's model, on the strength of its higher validation accuracy. The application's default confidence remains 0.25. The F1-optimal value of 0.29 was measured on the test split, and adopting it would let the test data influence a design decision.

### Experiments

**E2, formats and precision.** All variants were evaluated on the same 1,000 validation images with the same square 640 × 640 input. (A first run that let only the PyTorch variants use rectangular batches was discarded, because it mixed preprocessing with format.)

* **Converting to ONNX did not change accuracy.** ONNX FP32 matched PyTorch FP32 exactly (mAP@0.5:0.95 0.3176).
* **16-bit inference on the Apple GPU was faster at no cost.** It was about 20 % faster than 32-bit (40.4 ms against 47.9 ms per image; 24 % in the first run), with unchanged accuracy (0.3181). The application therefore now uses 16-bit inference on the GPU by default.
* **8-bit integer quantisation cost little accuracy.** With the detection head kept in floating point, INT8 lost 0.007 mAP@0.5:0.95 (0.3109), about 2 % of the score. It cut the file from 38.2 MB to 11.5 MB and was the fastest CPU option: 78.4 ms against 116.2 ms for ONNX FP32 and 96.1 ms for PyTorch on the CPU. That makes it the natural format for a device without a usable GPU, such as a phone.
* **Timings vary between runs.** Absolute timings differed by about 10 % between runs on the same laptop (for example 41.6 ms and 47.9 ms for FP32 on the GPU), so speeds are compared only within one run.

**E3, input size.** Running the 640-pixel model at other input sizes did not help (validation split). mAP@0.5:0.95 was highest at the training size of 640 pixels (0.330) and lower at 480 (0.321), 800 (0.323) and 960 pixels (0.302).

* **Potholes.** The pothole AP@0.5:0.95 rose only from 0.230 to 0.234 at 800 pixels and fell again at 960. Simply feeding larger images does not compensate for small potholes when the model learned its features at 640 pixels. Whether training at a higher resolution would help remains open (future work).
* **Speed.** 480 pixels was about 40 % faster (30.7 ms against 43.5 ms per image on the GPU) for a loss of 0.009 mAP@0.5:0.95. That is a reasonable option where speed matters more than the last point of accuracy, for example on slower hardware.

**E4, results per country.** Accuracy differed far more between countries than between the two models. On the test split, mAP@0.5:0.95 was:

| Subset | mAP@0.5:0.95 |
|---|---|
| China_MotorBike | 0.576 |
| United States | 0.397 |
| Japan | 0.276 |
| India | 0.177 |
| Czech Republic | 0.164 |

This also explains most of the weak pothole result. 513 of the 934 test potholes come from India, where the pothole AP@0.5:0.95 was 0.162. In the Japanese subset, potholes reached 0.313 (342 instances). The difficulty is therefore tied to the Indian images, whatever its cause (camera, road surface or annotation style), more than to potholes as such.

Two limits apply to this experiment:

* **Small samples.** Per-class values for small samples are unreliable, for example 19 potholes in the United States subset and 12 transverse cracks in the Indian one.
* **Description, not explanation.** Countries differ in several ways at once, so this experiment describes the differences without explaining them.

**E5, robustness.** On 1,000 test images (clean mAP@0.5:0.95 0.326), the synthetic corruptions had very different effects (relative drop at strengths 1, 2 and 3):

| Corruption | Strength 1 | Strength 2 | Strength 3 |
|---|---|---|---|
| Motion blur | −32 % | −74 % | −93 % |
| JPEG compression | −14 % | −45 % | −79 % |
| Sensor noise | −12 % | −38 % | −71 % |
| Low light | −4 % | −25 % | −70 % |
| Rain | −15 % | −26 % | −40 % |
| Fog | −0.7 % | −2.7 % | −6.6 % |

* **Motion blur is the model's main weakness.** Even the mildest setting, a blur of under 1 % of the image width, cost about a third of the accuracy. The practical lesson for road inspection is a firmly mounted camera and a short exposure time, or a lower driving speed.
* **Fog and moderate darkness were tolerated well.**
* **Heavy compression and noise were not.** That matters for cheap cameras and for video streamed over a weak connection.

These are synthetic approximations of real conditions. They indicate where the model is fragile, not its accuracy in real rain or at night.

## Limitations

The following limitations hold whatever the final numbers are.

* **Label quality.** RDD2022 annotations come from several teams and contain loose boxes and some boxes on road markings or joints. Noisy labels limit the achievable mAP, especially at strict IoU thresholds and for long cracks whose ends are ambiguous.
* **Single training run per model.** Each model was trained once with one seed. Small differences between the two models may lie within run-to-run variation and are reported as such.
* **Test split from the same sources.** The test split comes from the same five subsets as the training data. It measures performance on similar roads and cameras, not on a new city. Experiment E4 shows how much performance varies between subsets. A field test on local roads (future work) is the real test of transfer.
* **Synthetic corruptions.** Experiment E5 uses simplified models of darkness, blur, fog, rain, compression and noise. They indicate the direction and rough size of the effect, not real-world accuracy in those conditions.
* **Location of the device, not of the damage.** Every stored position is the camera's position, with the accuracy of the device's GPS (typically several metres outdoors). For videos, the position at the last frame in which the damage was seen is the best available estimate, not an exact location.
* **Hardware-specific speed.** Latency was measured on one Apple M1 laptop. Other machines will differ. The Core ML format, which could use Apple's Neural Engine, could not be tested with the available converter.
* **Background images.** 31.9 % of the images contain no target damage. They were kept to reduce false alarms. The effect of subsampling them was not studied.
* **No severity grading.** The system recognises the type of damage, not how severe it is.

## Future work

1. **Field test (E8).** Record drives on local roads with a phone or dashcam and a GPS logger. Evaluate detection and counting (E6) against manual counts, and check the map positions on site.
2. **Severity estimation (E7).** Define a severity rubric. Label about 200 detections by hand and measure how well a simple measure such as box area agrees with the human rating, using Cohen's κ.
3. **Higher-resolution training (E3b).** Retrain at 960 px to see whether thin cracks and small potholes are detected better when the model learns at that scale.
4. **Leave-one-country-out training (E4b).** Train on four subsets and test on the fifth, to measure how the model transfers to unseen countries.
5. **Training for robustness (E5b).** Retrain with stronger photometric augmentation (brightness, blur, noise) and repeat E5.
6. **On-device inference.** Run the model directly on the phone, so that a laptop is not needed in the vehicle.

## Conclusion

This project set out to detect four types of road damage with deep learning and to place each detection on a map using the GPS of the capturing device. Each objective from Chapter 1 was met, as follows.

1. **Leakage-controlled dataset.** 27,822 RDD2022 images from five countries were audited, de-duplicated with perceptual hashing and split 70/15/15, keeping near-duplicate groups together. The check in Chapter 7 confirmed that the remaining similarity between training and test images did not inflate the result (a difference of 0.001 mAP@0.5:0.95).
2. **Two detectors trained identically.** YOLO26s and YOLO11s were trained under the same conditions. YOLO26s was chosen on validation accuracy and reached, on the untouched test split, mAP@0.5 0.632 and mAP@0.5:0.95 0.328, slightly ahead of YOLO11s (0.624 and 0.319).
3. **Evaluation with standard metrics.** Evaluation covered precision, recall, F1, mAP, per-class results, a confusion matrix, image-level accuracy (0.904) and speed. The model recognises cracks better than potholes. The pothole weakness is concentrated in one country's images.
4. **Detection in photos, video and a live camera.** All three work, and tracking counts each damage instance once. The model runs at about 24 frames per second on the laptop's GPU, which is enough for live use.
5. **Locations from real positioning sources only.** Locations come from photo GPS tags, the browser's GPS and GPS tracks matched to videos by time, never from image content. Detections without a position are kept but not mapped.
6. **A working web application.** It has a database, a dashboard, an interactive map with filters, a heatmap and merging of repeat sightings, and CSV and PDF reports.
7. **Experiments on deployment and robustness.** 16-bit inference on the GPU is about 20 % faster at no cost in accuracy. 8-bit quantisation keeps 98 % of the accuracy at a third of the size. A larger input at test time does not help. Accuracy depends strongly on the country of the images, and motion blur is the condition that harms detection most.

The main open questions concern transfer to new roads and conditions: how well the model works on local roads, and how much retraining at a higher resolution or with blur and lighting augmentation would improve it. Both are measurable with the tools built here. A field test with one's own footage and GPS (Section 8.3) is the most important next step.
