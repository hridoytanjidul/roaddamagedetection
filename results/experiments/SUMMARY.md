# Phase 9 experiments

Model: `models/yolo26s_640/weights/best.pt`. Generated 2026-12-04 13:46.

## E2 — model formats on this Mac

val split, 1000 images (seed 42); Every variant evaluated with square 640×640 input; latency = median of 200 single images at 640 px, batch 1.

| variant | file_MB | mAP50 | mAP50-95 | mAP50-95_change_vs_first | latency_median_ms | fps | speedup_vs_first |
|---|---|---|---|---|---|---|---|
| pytorch_fp32_mps | 20.3 | 0.6366 | 0.3176 | 0.0 | 47.85 | 20.9 | 1.0 |
| pytorch_fp16_mps | 20.3 | 0.6361 | 0.3181 | 0.0005 | 40.38 | 24.8 | 1.18 |
| pytorch_fp32_cpu | 20.3 | 0.6366 | 0.3176 | 0.0 | 96.07 | 10.4 | 0.5 |
| onnx_fp32_cpu | 38.2 | 0.6366 | 0.3176 | 0.0 | 116.19 | 8.6 | 0.41 |
| onnx_int8_cpu | 11.5 | 0.6233 | 0.3109 | -0.0067 | 78.38 | 12.8 | 0.61 |

Core ML could not be tested: coremltools 9.0 does not support PyTorch 2.15.

## E3 — inference input size

Same trained model (trained at 640 px); val split, 4170 images; latency on mps, median of 100 single images.

| imgsz | mAP50 | mAP50-95 | AP50-95_longitudinal_crack | AP50-95_transverse_crack | AP50-95_alligator_crack | AP50-95_pothole | latency_median_ms | fps |
|---|---|---|---|---|---|---|---|---|
| 480 | 0.6327 | 0.3213 | 0.3753 | 0.293 | 0.3892 | 0.2275 | 30.68 | 32.6 |
| 640 | 0.6389 | 0.3301 | 0.3906 | 0.311 | 0.3891 | 0.2297 | 43.45 | 23.0 |
| 800 | 0.6384 | 0.3234 | 0.3781 | 0.3054 | 0.3757 | 0.2343 | 64.28 | 15.6 |
| 960 | 0.615 | 0.3016 | 0.3575 | 0.2828 | 0.3468 | 0.2194 | 88.86 | 11.3 |

## E4 — results per country

test split. Per-class AP is unreliable where a country has few instances of that class (see the n_ columns in results.csv).

| country | images | instances | precision | recall | mAP50 | mAP50-95 | AP50-95_longitudinal_crack | AP50-95_transverse_crack | AP50-95_alligator_crack | AP50-95_pothole |
|---|---|---|---|---|---|---|---|---|---|---|
| all countries | 4,195 | 6,410 | 0.6695 | 0.5803 | 0.6324 | 0.3277 | 0.3976 | 0.3051 | 0.3686 | 0.2394 |
| China_MotorBike | 331 | 891 | 0.887 | 0.8554 | 0.902 | 0.5764 | 0.5382 | 0.5759 | 0.5667 | 0.6248 |
| Czech | 422 | 240 | 0.4771 | 0.3322 | 0.3682 | 0.1642 | 0.2662 | 0.0923 | 0.2082 | 0.0901 |
| India | 1,154 | 1,062 | 0.4868 | 0.4197 | 0.4098 | 0.1774 | 0.1962 | 0.0384 | 0.3129 | 0.1622 |
| Japan | 1,572 | 2,563 | 0.6453 | 0.5298 | 0.5811 | 0.2757 | 0.2249 | 0.2014 | 0.3635 | 0.3132 |
| United_States | 716 | 1,654 | 0.6977 | 0.5977 | 0.6433 | 0.3972 | 0.4764 | 0.3517 | 0.4442 | 0.3166 |

## E5 — robustness to synthetic corruptions

test split, 1000 images. Strength 0 = clean (same pipeline, no corruption). Synthetic conditions approximate real ones; they do not replace a field test.

| corruption | strength | mAP50 | mAP50-95 | mAP50-95_relative_drop_pct | recall |
|---|---|---|---|---|---|
| clean | 0 | 0.6252 | 0.3263 | 0.0 | 0.5809 |
| low_light | 1 | 0.5934 | 0.3131 | 4.0 | 0.5256 |
| low_light | 2 | 0.4765 | 0.2442 | 25.2 | 0.4254 |
| low_light | 3 | 0.1981 | 0.0992 | 69.6 | 0.2258 |
| motion_blur | 1 | 0.4484 | 0.222 | 32.0 | 0.4399 |
| motion_blur | 2 | 0.1921 | 0.0834 | 74.4 | 0.2199 |
| motion_blur | 3 | 0.0646 | 0.0242 | 92.6 | 0.0915 |
| fog | 1 | 0.6172 | 0.324 | 0.7 | 0.5477 |
| fog | 2 | 0.6055 | 0.3176 | 2.7 | 0.5506 |
| fog | 3 | 0.5801 | 0.3048 | 6.6 | 0.5517 |
| rain | 1 | 0.5275 | 0.2769 | 15.1 | 0.4882 |
| rain | 2 | 0.4485 | 0.2405 | 26.3 | 0.4293 |
| rain | 3 | 0.3616 | 0.1945 | 40.4 | 0.3538 |
| jpeg | 1 | 0.551 | 0.2814 | 13.8 | 0.5029 |
| jpeg | 2 | 0.3692 | 0.1781 | 45.4 | 0.3463 |
| jpeg | 3 | 0.1546 | 0.0703 | 78.5 | 0.1599 |
| noise | 1 | 0.5649 | 0.2887 | 11.5 | 0.5256 |
| noise | 2 | 0.4008 | 0.2033 | 37.7 | 0.3924 |
| noise | 3 | 0.196 | 0.0948 | 70.9 | 0.2271 |
