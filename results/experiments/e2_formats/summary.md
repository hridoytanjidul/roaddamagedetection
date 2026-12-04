# E2 — model formats on this Mac

val split, 1000 images (seed 42); Every variant evaluated with square 640×640 input; latency = median of 200 single images at 640 px, batch 1.

| variant | file_MB | mAP50 | mAP50-95 | mAP50-95_change_vs_first | latency_median_ms | fps | speedup_vs_first |
|---|---|---|---|---|---|---|---|
| pytorch_fp32_mps | 20.3 | 0.6366 | 0.3176 | 0.0 | 47.85 | 20.9 | 1.0 |
| pytorch_fp16_mps | 20.3 | 0.6361 | 0.3181 | 0.0005 | 40.38 | 24.8 | 1.18 |
| pytorch_fp32_cpu | 20.3 | 0.6366 | 0.3176 | 0.0 | 96.07 | 10.4 | 0.5 |
| onnx_fp32_cpu | 38.2 | 0.6366 | 0.3176 | 0.0 | 116.19 | 8.6 | 0.41 |
| onnx_int8_cpu | 11.5 | 0.6233 | 0.3109 | -0.0067 | 78.38 | 12.8 | 0.61 |

Core ML could not be tested: coremltools 9.0 does not support PyTorch 2.15.
