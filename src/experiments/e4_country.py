"""
E4 — How well does the model work in each country?

RDD2022 photos come from different countries, with different cameras, image sizes, road
surfaces and annotation habits. For example, the United States images carry Google watermarks
(seen during the Phase 1 audit), and the China_MotorBike subset is, as its name says, captured
from a motorbike. One model is trained on all five subsets. This analysis splits the TEST set by
country and evaluates each part separately, which shows where the model is weak and how much
the domain matters.

It does not retrain anything. The stronger version, leave-one-country-out training (train on four
countries, test on the fifth), needs five extra GPU training runs and is optional future work.

    python -m src.experiments.e4_country --weights models/yolo26s_640/weights/best.pt
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from src.config import CLASS_CODES, CLASS_NAMES, YOLO_DATASET_DIR
from src.experiments.common import (EXP_DIR, add_common_args, check_output, country_of, evaluate, flat, meta_for,
                                    pick_images, save, table)


def instances(images: list[Path], split: str) -> Counter:
    c = Counter()
    for p in images:
        lab = YOLO_DATASET_DIR / "labels" / split / f"{p.stem}.txt"
        if lab.exists():
            for line in lab.read_text().splitlines():
                if line.strip():
                    c[CLASS_CODES[int(line.split()[0])]] += 1
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description="E4: per-country evaluation")
    add_common_args(ap, split_default="test", limit_default=0)
    args = ap.parse_args()
    out = args.out or EXP_DIR / "e4_country"
    check_output(args.weights, out)

    from ultralytics import YOLO
    model = YOLO(args.weights)
    images = pick_images(args.split, args.limit)
    by_country: dict[str, list[Path]] = {}
    for p in images:
        by_country.setdefault(country_of(p), []).append(p)

    rows = []
    for country, imgs in [("all countries", images)] + sorted(by_country.items()):
        print(f"\n=== {country}: {len(imgs)} images ===")
        inst = instances(imgs, args.split)
        m = evaluate(model, imgs, args.split, device=args.device)
        row = {"country": country, "images": len(imgs), "instances": sum(inst.values()),
               **{f"n_{c}": inst.get(c, 0) for c in CLASS_CODES}, **flat(m)}
        rows.append(row)

    cols = ["country", "images", "instances", "precision", "recall", "mAP50", "mAP50-95"] + \
           [f"AP50-95_{CLASS_NAMES[c]}" for c in CLASS_CODES]
    md = (f"# E4 — results per country\n\n{args.split} split. Per-class AP is unreliable where a country "
          f"has few instances of that class (see the n_ columns in results.csv).\n\n" + table(rows, cols) + "\n")
    save(out, rows, meta_for(args.weights, args.split, images), md)
    plot(rows[1:], out / "e4_country.png")


def plot(rows, path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from src.plot_style import INK_2, apply_style
    apply_style()
    rows = sorted(rows, key=lambda r: r["mAP50-95"])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(rows) + 1.2))
    ax.barh(y, [r["mAP50-95"] for r in rows], color="#2a78d6", height=0.6)
    ax.set_yticks(y, [f"{r['country'].replace('_', ' ')} ({r['images']} images)" for r in rows])
    for yi, r in zip(y, rows):
        ax.annotate(f"{r['mAP50-95']:.3f}", (r["mAP50-95"], yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK_2)
    ax.set_title("E4: mAP@0.5:0.95 on the test images of each country")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
