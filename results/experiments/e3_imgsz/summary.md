# E3 — inference input size

Same trained model (trained at 640 px); val split, 4170 images; latency on mps, median of 100 single images.

| imgsz | mAP50 | mAP50-95 | AP50-95_longitudinal_crack | AP50-95_transverse_crack | AP50-95_alligator_crack | AP50-95_pothole | latency_median_ms | fps |
|---|---|---|---|---|---|---|---|---|
| 480 | 0.6327 | 0.3213 | 0.3753 | 0.293 | 0.3892 | 0.2275 | 30.68 | 32.6 |
| 640 | 0.6389 | 0.3301 | 0.3906 | 0.311 | 0.3891 | 0.2297 | 43.45 | 23.0 |
| 800 | 0.6384 | 0.3234 | 0.3781 | 0.3054 | 0.3757 | 0.2343 | 64.28 | 15.6 |
| 960 | 0.615 | 0.3016 | 0.3575 | 0.2828 | 0.3468 | 0.2194 | 88.86 | 11.3 |
