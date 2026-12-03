"""
E3 — Input size at inference time: does a larger image help thin cracks, and what does it cost?

The model was trained at 640 px. Here the SAME trained model is run at 480, 640, 800 and 960 px.
Thin longitudinal (D00) and transverse (D10) cracks are only a few pixels wide; shrinking a
1,000–4,000 px photo to 640 px may erase them, so a larger input could raise their AP.

This is a test-time experiment only. Retraining at 960 px (the stronger version of the question)
needs about 2.2× the GPU time per epoch and is listed as optional future work.

Measured on the VALIDATION split, because the result decides the app's input size.

    python -m src.experiments.e3_imgsz --weights models/yolo26s_640/weights/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.config import CLASS_CODES, CLASS_COLORS_HEX, CLASS_NAMES, SEED
from src.experiments.common import (EXP_DIR, add_common_args, check_output, evaluate, flat, meta_for, pick_images,
                                    save, split_images, table)


def main() -> None:
    ap = argparse.ArgumentParser(description="E3: inference input size")
    add_common_args(ap, split_default="val", limit_default=0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[480, 640, 800, 960])
    ap.add_argument("--bench-n", type=int, default=100)
    args = ap.parse_args()
    out = args.out or EXP_DIR / "e3_imgsz"
    check_output(args.weights, out)

    from ultralytics import YOLO
    from src.evaluation.benchmark import bench
    from src.inference.detector import auto_device

    device = args.device or auto_device()
    images = pick_images(args.split, args.limit)
    rng = np.random.default_rng(SEED)
    bench_imgs = [cv2.imread(str(p)) for p in rng.choice(split_images("test"), args.bench_n, replace=False)]
    model = YOLO(args.weights)
    rows = []
    for s in args.sizes:
        print(f"\n=== imgsz {s} ===")
        m = evaluate(model, images, args.split, imgsz=s, device=device, batch=8 if s > 800 else 16)
        b = bench(model, bench_imgs, device, s)
        rows.append({"imgsz": s, **flat(m), "latency_median_ms": b["median_ms"], "fps": b["fps_from_median"]})

    cols = ["imgsz", "mAP50", "mAP50-95"] + [f"AP50-95_{CLASS_NAMES[c]}" for c in CLASS_CODES] + ["latency_median_ms", "fps"]
    md = (f"# E3 — inference input size\n\nSame trained model (trained at 640 px); {args.split} split, "
          f"{len(images)} images; latency on {device}, median of {args.bench_n} single images.\n\n"
          + table(rows, cols) + "\n")
    save(out, rows, meta_for(args.weights, args.split, images, device=device), md)
    plot(rows, out / "e3_imgsz.png")


def plot(rows, path: Path) -> None:
    import matplotlib.pyplot as plt
    from src.plot_style import INK, INK_2, apply_style
    apply_style()
    sizes = [r["imgsz"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ends = []
    for c in CLASS_CODES:
        key = f"AP50-95_{CLASS_NAMES[c]}"
        ys = [r[key] if r[key] == r[key] else np.nan for r in rows]          # NaN-safe
        a1.plot(sizes, ys, marker="o", markersize=5, color=CLASS_COLORS_HEX[c])
        if ys[-1] == ys[-1]:
            ends.append([ys[-1], f"{c} {CLASS_NAMES[c].replace('_', ' ')}"])
    # spread end labels apart so converging lines don't produce overlapping text
    lo, hi = a1.get_ylim()
    gap = (hi - lo) * 0.07
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, text in ends:
        a1.annotate(text, (sizes[-1], y), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK_2)
    a1.set_xticks(sizes)
    a1.set_xlabel("input size (px)")
    a1.set_title("AP@0.5:0.95 per damage type")
    a1.set_xlim(sizes[0] - 40, sizes[-1] + 220)
    a2.plot(sizes, [r["latency_median_ms"] for r in rows], marker="o", markersize=5, color=INK)
    a2.set_xticks(sizes)
    a2.set_xlabel("input size (px)")
    a2.set_title("Latency per image (ms)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
