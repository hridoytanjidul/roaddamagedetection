# E5 — robustness to synthetic corruptions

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
