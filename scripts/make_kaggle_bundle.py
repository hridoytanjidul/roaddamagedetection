"""
Pack everything Kaggle needs (except the images) into ONE small zip:

    dist/rdd_kaggle_bundle.zip  (a few MB)
      rdd_project/
        KAGGLE_BUNDLE.txt                 marker the Kaggle notebook searches for
        src/ ...                          all project code
        configs/*.yaml                    augmentation policy (data.yaml is rebuilt)
        requirements*.txt
        data/interim/{images,boxes,split}.csv      → identical split on Kaggle
        results/data_audit/*.json, split_summary.csv
        notebooks/02_train_yolo_kaggle.ipynb

The images themselves are downloaded on Kaggle directly from figshare, which
is much faster than uploading 2 GB from home.

Usage (from the project root):   python scripts/make_kaggle_bundle.py
"""
from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "rdd_kaggle_bundle.zip"
PREFIX = "rdd_project"

INCLUDE = [
    *sorted((ROOT / "src").rglob("*.py")),
    *sorted((ROOT / "configs").glob("augmentation.yaml")),
    ROOT / "requirements.txt", ROOT / "requirements-lock.txt",
    ROOT / "data/interim/images.csv", ROOT / "data/interim/boxes.csv", ROOT / "data/interim/split.csv",
    ROOT / "results/data_audit/split_summary.csv", ROOT / "results/data_audit/split_report.json",
    ROOT / "results/data_audit/audit_report.json", ROOT / "results/data_audit/dedup_report.json",
    ROOT / "notebooks/02_train_yolo_kaggle.ipynb",
]


def main() -> None:
    missing = [p for p in INCLUDE if not p.exists()]
    if missing:
        raise SystemExit("Missing files (run the Phase 1 pipeline first):\n  " +
                         "\n  ".join(str(p.relative_to(ROOT)) for p in missing))
    summary = pd.read_csv(ROOT / "results/data_audit/split_summary.csv")
    marker = (
        "RDD road-damage project bundle for Kaggle\n"
        f"created: {datetime.now().isoformat(timespec='seconds')}\n"
        + "".join(f"{r.split}: {r.images} images, {r.boxes} boxes\n" for r in summary.itertuples())
    )
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{PREFIX}/KAGGLE_BUNDLE.txt", marker)
        for p in INCLUDE:
            zf.write(p, f"{PREFIX}/{p.relative_to(ROOT).as_posix()}")
    print(f"Wrote {OUT}  ({OUT.stat().st_size / 1e6:.1f} MB, {len(INCLUDE) + 1} files)")
    print("Upload this file to Kaggle as a new private Dataset (see docs/KAGGLE_GUIDE.md).")


if __name__ == "__main__":
    main()
