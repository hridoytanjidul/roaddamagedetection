"""
Exploratory data analysis (EDA): class distribution, per-country and per-split
balance, box sizes / shapes / positions, image sizes.

Every number comes from the actual annotation files; nothing is hard-coded.

Outputs
-------
  results/figures/data/class_distribution.png
  results/figures/data/class_by_country.png
  results/figures/data/split_class_balance.png
  results/figures/data/boxes_per_image.png
  results/figures/data/box_geometry.png
  results/figures/data/box_centers.png
  results/data_audit/dataset_summary.md      tables for the thesis

Usage
-----
    python -m src.data_prep.analyze
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import (CLASS_CODES, CLASS_COLORS_HEX, CLASS_NAMES, DATA_AUDIT_DIR, DATA_FIG_DIR,
                        INTERIM_DIR)
from src.plot_style import INK, INK_2, SEQ_CMAP, apply_style, bar_labels, plt
from src.utils import md_table

SPLITS = ["train", "val", "test"]
LABELS = [f"{c}\n{CLASS_NAMES[c].replace('_', ' ')}" for c in CLASS_CODES]
COLORS = [CLASS_COLORS_HEX[c] for c in CLASS_CODES]


def main() -> None:
    apply_style()
    DATA_FIG_DIR.mkdir(parents=True, exist_ok=True)
    images = pd.read_csv(INTERIM_DIR / "images.csv")
    boxes = pd.read_csv(INTERIM_DIR / "boxes.csv")
    split_path = INTERIM_DIR / "split.csv"
    split = pd.read_csv(split_path) if split_path.exists() else None

    ok = images[images.status == "ok"]
    if split is not None:                         # analyse exactly the images that are used
        ok = ok[ok.image_id.isin(split.image_id)]
        boxes = boxes[boxes.image_id.isin(split.image_id)]
        boxes = boxes.merge(split[["image_id", "split"]], on="image_id")
    boxes = boxes.assign(
        bw=boxes.xmax - boxes.xmin, bh=boxes.ymax - boxes.ymin,
        cx=(boxes.xmin + boxes.xmax) / 2 / boxes.img_w, cy=(boxes.ymin + boxes.ymax) / 2 / boxes.img_h)
    boxes["rel_size"] = np.sqrt(boxes.bw * boxes.bh / (boxes.img_w * boxes.img_h)) * 100
    boxes["aspect_hw"] = boxes.bh / boxes.bw

    # ---- 1. class distribution ------------------------------------------------------------
    n_boxes = boxes.class_code.value_counts().reindex(CLASS_CODES, fill_value=0)
    n_imgs = boxes.groupby("class_code").image_id.nunique().reindex(CLASS_CODES, fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, series, title in [(axes[0], n_boxes, "Damage instances (boxes) per class"),
                              (axes[1], n_imgs, "Images containing each class")]:
        bars = ax.bar(LABELS, series.values, color=COLORS, width=0.6)
        bar_labels(ax, bars)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("boxes")
    axes[1].set_ylabel("images")
    fig.tight_layout()
    fig.savefig(DATA_FIG_DIR / "class_distribution.png")
    plt.close(fig)

    # ---- 2. class by country (heatmap) ----------------------------------------------------
    ct = pd.crosstab(boxes.country, boxes.class_code).reindex(columns=CLASS_CODES, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(ct) + 1.4))
    im = ax.imshow(ct.values, cmap=SEQ_CMAP, aspect="auto")
    ax.set_xticks(range(len(CLASS_CODES)), LABELS, fontsize=8)
    ax.set_yticks(range(len(ct)), ct.index)
    ax.grid(False)
    vmax = ct.values.max()
    for (i, j), v in np.ndenumerate(ct.values):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=9,
                color="#ffffff" if v > 0.55 * vmax else INK)
    ax.set_title("Boxes per class and country")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(DATA_FIG_DIR / "class_by_country.png")
    plt.close(fig)

    # ---- 3. split balance (small multiples: one panel per class) --------------------------
    if split is not None:
        pct = (pd.crosstab(boxes.split, boxes.class_code, normalize="index") * 100) \
            .reindex(index=SPLITS, columns=CLASS_CODES)
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
        for ax, c in zip(axes, CLASS_CODES):
            bars = ax.bar(SPLITS, pct[c].values, color=CLASS_COLORS_HEX[c], width=0.6)
            bar_labels(ax, bars, fmt="{:.1f}%")
            ax.set_title(f"{c} {CLASS_NAMES[c].replace('_', ' ')}", fontsize=10)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("% of the split's boxes")
        fig.suptitle("Class mix is the same in train, val and test (stratified split)",
                     x=0.01, ha="left", fontsize=11, weight="bold")
        fig.tight_layout()
        fig.savefig(DATA_FIG_DIR / "split_class_balance.png")
        plt.close(fig)

    # ---- 4. boxes per image ---------------------------------------------------------------
    per_img = ok.set_index("image_id").n_boxes
    fig, ax = plt.subplots(figsize=(7, 3.5))
    top = int(min(per_img.max(), 15))
    counts = per_img.clip(upper=top).value_counts().reindex(range(top + 1), fill_value=0)
    bars = ax.bar([str(i) if i < top else f"{top}+" for i in counts.index], counts.values,
                  color=INK_2, width=0.7)
    bar_labels(ax, bars)
    ax.set(title="Boxes per image (0 = background image)", xlabel="boxes in image", ylabel="images")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(DATA_FIG_DIR / "boxes_per_image.png")
    plt.close(fig)

    # ---- 5. box geometry --------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title, ylab, log in [
        (axes[0], "rel_size", "Box size relative to image", "sqrt(box area / image area)  [%]", False),
        (axes[1], "aspect_hw", "Box shape (height ÷ width)", "height / width  (log scale)", True)]:
        data = [boxes.loc[boxes.class_code == c, col].values for c in CLASS_CODES]
        bp = ax.boxplot(data, tick_labels=LABELS, patch_artist=True, widths=0.5, showfliers=False,
                        medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK_2),
                        capprops=dict(color=INK_2))
        for patch, col_hex in zip(bp["boxes"], COLORS):
            patch.set(facecolor=col_hex, edgecolor=INK_2, alpha=0.9)
        if log:
            ax.set_yscale("log")
            ax.axhline(1, color=INK_2, lw=0.8, ls=":")
            ax.annotate("square", (4.45, 1), fontsize=8, color=INK_2, va="center")
        ax.set(title=title, ylabel=ylab)
        ax.grid(axis="x", visible=False)
    fig.text(0.01, -0.02, "Boxes show the middle 50 % of values, the line is the median; "
             "whiskers span 1.5×IQR (outliers hidden).", fontsize=8, color=INK_2)
    fig.tight_layout()
    fig.savefig(DATA_FIG_DIR / "box_geometry.png")
    plt.close(fig)

    # ---- 6. where damage appears in the frame ---------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, c in zip(axes, CLASS_CODES):
        sub = boxes[boxes.class_code == c]
        ax.hist2d(sub.cx, sub.cy, bins=24, range=[[0, 1], [0, 1]], cmap=SEQ_CMAP)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(f"{c} {CLASS_NAMES[c].replace('_', ' ')}", fontsize=10)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
    axes[0].set_ylabel("y (0 = top of image)")
    fig.suptitle("Where box centres fall in the image (darker = more boxes)",
                 x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(DATA_FIG_DIR / "box_centers.png")
    plt.close(fig)

    # ---- summary tables ---------------------------------------------------------------------
    per_country = ok.groupby("country").agg(images=("image_id", "count"),
                                           background=("n_boxes", lambda s: int((s == 0).sum())),
                                           boxes=("n_boxes", "sum"))
    per_country = per_country.join(ct).fillna(0).astype(int)
    per_country.loc["TOTAL"] = per_country.sum()
    sizes = ok.groupby(["country", "width", "height"]).size().rename("images").reset_index()
    geom = boxes.groupby("class_code").agg(
        boxes=("rel_size", "size"), median_rel_size_pct=("rel_size", "median"),
        median_height_over_width=("aspect_hw", "median")).reindex(CLASS_CODES).round(2)
    imbalance = round(n_boxes.max() / max(n_boxes.min(), 1), 2)

    lines = ["# Dataset summary (generated by src/data_prep/analyze.py)", "",
             f"Images used: {len(ok):,} — background (no damage): {int((ok.n_boxes == 0).sum()):,} "
             f"({100 * (ok.n_boxes == 0).mean():.1f} %) — boxes: {len(boxes):,}",
             f"Class imbalance (largest ÷ smallest class): {imbalance}",
             f"Median boxes per damaged image: {per_img[per_img > 0].median():.0f}", "",
             "## Per country", md_table(per_country, index=True), "",
             "## Box geometry per class", md_table(geom, index=True), "",
             "## Image sizes", md_table(sizes)]
    if split is not None:
        lines += ["", "## Per split", md_table(pd.read_csv(DATA_AUDIT_DIR / "split_summary.csv"))]
        rep = json.loads((DATA_AUDIT_DIR / "split_report.json").read_text())
        lines += ["", "## Leakage check", "```json", json.dumps(rep["leakage_check"], indent=2), "```"]
    (DATA_AUDIT_DIR / "dataset_summary.md").write_text("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nFigures written to {DATA_FIG_DIR}")


if __name__ == "__main__":
    main()
