# Discussion and conclusion

## Discussion of the results

### Overall accuracy of the deployed model

On the 4,195 test images, YOLO26s reached:

* precision 0.670, recall 0.580 and F1 0.622, at its F1-optimal confidence of 0.29;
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

### Comparison with YOLO11s, speed and experiments

[PENDING] Written when the YOLO11s test evaluation, the speed benchmark and experiments E2–E5 have finished.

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

[PENDING] The final conclusion summarises how far each objective in Chapter 1 was met, quoting the measured results. It is written once Chapter 7 is complete.
