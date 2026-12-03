"""
Preview the training-time augmentation (configs/augmentation.yaml).

It runs the real Ultralytics training data pipeline — the same code that will
feed the model in Phase 2 — on a few training images and draws the
(transformed) boxes, so you can confirm the labels still line up after mosaic,
scaling, flipping and colour changes.

Output: results/figures/data/augmentation_preview.png

Usage
-----
    python -m src.data_prep.augment_preview
"""
from __future__ import annotations

import argparse

import numpy as np
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset

from src.config import CLASS_CODES, CONFIGS_DIR, DATA_FIG_DIR, SEED
from src.inference.drawing import draw_boxes
from src.plot_style import apply_style, plt


def main() -> None:
    ap = argparse.ArgumentParser(description="Render augmented training samples")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    np.random.seed(SEED)

    aug = yaml.safe_load((CONFIGS_DIR / "augmentation.yaml").read_text())
    aug.pop("close_mosaic", None)            # an epoch schedule, not a transform
    cfg = get_cfg(overrides={"imgsz": args.imgsz, "task": "detect", "mode": "train", **aug})
    data = check_det_dataset(str(CONFIGS_DIR / "data.yaml"))
    ds = build_yolo_dataset(cfg, data["train"], batch=args.n, data=data, mode="train")

    apply_style()
    plt.rcParams["axes.grid"] = False
    cols = 4
    rows = int(np.ceil(args.n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.4))
    rng = np.random.default_rng(SEED)
    for ax, idx in zip(axes.ravel(), rng.choice(len(ds), size=args.n, replace=False)):
        item = ds[int(idx)]
        img = item["img"].numpy().transpose(1, 2, 0)          # CHW RGB → HWC RGB
        h, w = img.shape[:2]
        boxes = []
        for (cx, cy, bw, bh), c in zip(item["bboxes"].numpy(), item["cls"].numpy().ravel()):
            boxes.append((CLASS_CODES[int(c)], (cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h))
        bgr = np.ascontiguousarray(img[:, :, ::-1])
        ax.imshow(draw_boxes(bgr, boxes, show_names=False)[:, :, ::-1])
        ax.set_title(f"{len(boxes)} boxes", fontsize=8, loc="center", weight="normal")
        ax.axis("off")
    fig.suptitle("Augmented training samples (mosaic, scale, flip, HSV) with transformed labels",
                 fontsize=11, weight="bold")
    fig.tight_layout()
    out = DATA_FIG_DIR / "augmentation_preview.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
