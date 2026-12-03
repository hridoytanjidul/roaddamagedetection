"""
Image + annotation visualisation: draws the ground-truth boxes on random
sample images, so you can check by eye that the labels are correct.

Outputs (results/figures/data/)
    samples_overview.png      one row per class + one row of background images
    samples_<CLASS>.png       a larger grid for each class

Usage
-----
    python -m src.data_prep.visualize            # 4 per row in overview, 9 per class grid
    python -m src.data_prep.visualize --per-class 16
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from src.config import CLASS_CODES, CLASS_NAMES, DATA_FIG_DIR, INTERIM_DIR, PROJECT_ROOT, SEED
from src.inference.drawing import draw_boxes
from src.plot_style import apply_style, plt


def load_annotated(image_id: str, images: pd.DataFrame, by_image: dict) -> np.ndarray:
    meta = images.loc[image_id]
    img = cv2.imread(str(PROJECT_ROOT / meta.image_path))
    g = by_image.get(image_id)
    boxes = [] if g is None else list(g[["class_code", "xmin", "ymin", "xmax", "ymax"]]
                                      .itertuples(index=False, name=None))
    return cv2.cvtColor(draw_boxes(img, boxes, show_names=False), cv2.COLOR_BGR2RGB)


def grid(ids, images, by_image, cols, title, out, row_titles=None):
    rows = int(np.ceil(len(ids) / cols)) if row_titles is None else len(row_titles)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for k, image_id in enumerate(ids):
        if image_id is None:
            continue
        ax = axes.ravel()[k]
        ax.imshow(load_annotated(image_id, images, by_image))
        ax.set_title(f"{image_id}", fontsize=8, loc="center", weight="normal")
    if row_titles:
        for r, t in enumerate(row_titles):
            axes[r, 0].text(-0.06, 0.5, t, transform=axes[r, 0].transAxes, rotation=90,
                            ha="right", va="center", fontsize=10, weight="bold")
    fig.suptitle(title, fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw ground-truth boxes on sample images")
    ap.add_argument("--per-row", type=int, default=4)
    ap.add_argument("--per-class", type=int, default=9)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    apply_style()
    plt.rcParams["axes.grid"] = False

    images = pd.read_csv(INTERIM_DIR / "images.csv")
    images = images[images.status == "ok"].set_index("image_id")
    boxes = pd.read_csv(INTERIM_DIR / "boxes.csv")
    by_image = {k: g for k, g in boxes.groupby("image_id")}
    DATA_FIG_DIR.mkdir(parents=True, exist_ok=True)

    def sample(pool, n):
        pool = sorted(pool)
        return list(rng.choice(pool, size=min(n, len(pool)), replace=False)) if pool else []

    # overview: one row per class, plus background
    ids, titles = [], []
    for c in CLASS_CODES:
        chosen = sample(set(boxes[boxes.class_code == c].image_id), args.per_row)
        ids += chosen + [None] * (args.per_row - len(chosen))
        titles.append(f"{c} {CLASS_NAMES[c].replace('_', ' ')}")
    bg = sample(set(images.index[images.n_boxes == 0]), args.per_row)
    ids += bg + [None] * (args.per_row - len(bg))
    titles.append("background (no damage)")
    grid(ids, images, by_image, args.per_row,
         "Ground-truth annotations (all boxes in each image are drawn)",
         DATA_FIG_DIR / "samples_overview.png", row_titles=titles)

    for c in CLASS_CODES:
        chosen = sample(set(boxes[boxes.class_code == c].image_id), args.per_class)
        cols = int(np.ceil(np.sqrt(len(chosen)))) or 1
        grid(chosen, images, by_image, cols,
             f"Images containing {c} ({CLASS_NAMES[c].replace('_', ' ')})",
             DATA_FIG_DIR / f"samples_{c}.png")
    print(f"Sample grids written to {DATA_FIG_DIR}")


if __name__ == "__main__":
    main()
