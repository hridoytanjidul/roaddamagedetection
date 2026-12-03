"""
Verify the built YOLO dataset against the split summary from Phase 1.

On Kaggle the dataset is rebuilt from figshare, so this check proves the
rebuilt copy is identical to the local one: the same images in each split, the
same number of boxes and background images, and every label valid.

Usage:  python -m src.data_prep.verify      (exit code 1 on any mismatch)
"""
from __future__ import annotations

import sys

import pandas as pd

from src.config import DATA_AUDIT_DIR, INTERIM_DIR, YOLO_DATASET_DIR


def main() -> None:
    expected = pd.read_csv(DATA_AUDIT_DIR / "split_summary.csv").set_index("split")
    split = pd.read_csv(INTERIM_DIR / "split.csv")
    ok = True
    for s in ["train", "val", "test"]:
        img_dir, lbl_dir = YOLO_DATASET_DIR / "images" / s, YOLO_DATASET_DIR / "labels" / s
        images = {p.stem for p in img_dir.iterdir()} if img_dir.exists() else set()
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        lines = [ln for f in labels for ln in f.read_text().splitlines() if ln.strip()]
        bad = sum(1 for ln in lines if len(ln.split()) != 5 or int(ln.split()[0]) not in range(4)
                  or not all(0.0 <= float(v) <= 1.0 for v in ln.split()[1:]))
        background = sum(1 for f in labels if f.stat().st_size == 0)
        wanted = set(split.loc[split.split == s, "image_id"])
        checks = {
            "same image ids as split.csv": images == wanted,
            "every image has a label file": images == {f.stem for f in labels},
            f"boxes = {expected.loc[s, 'boxes']}": len(lines) == expected.loc[s, "boxes"],
            f"background = {expected.loc[s, 'background_images']}":
                background == expected.loc[s, "background_images"],
            "all labels valid": bad == 0,
        }
        print(f"{s:5s}: {len(images):6d} images, {len(lines):6d} boxes, {background:5d} background")
        for name, passed in checks.items():
            print(f"       [{'OK' if passed else 'FAIL'}] {name}")
            ok &= passed
    print("\nDataset verified: identical to the Phase 1 split." if ok else "\nDATASET MISMATCH — see FAIL lines.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
