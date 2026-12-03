# Discussion and conclusion

## Discussion of the results

[PENDING] This section is written once the results in Chapter 7 are final. It will interpret the measured numbers: the YOLO26s–YOLO11s comparison, the classes and countries where the model is weak, the size of any leakage gap, the speed and accuracy trade-offs of E2 and E3, and the robustness findings of E5. It will not compare them with challenge results measured on other test sets.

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
