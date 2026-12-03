"""
Step 4 — Leakage-safe train / validation / test split (70 / 15 / 15).

Rules
-----
* exact duplicate files are reduced to a single copy before splitting
* every near-duplicate group (from dedup.py) goes to exactly ONE split
* the split is stratified by country and by the rarest damage class in each
  image, so every split has a similar mix of countries and classes
* a fixed random seed makes the split reproducible
* the TEST split is then frozen: it is used once, for the final evaluation in
  Phase 3, and never for choosing hyper-parameters (that is what VAL is for)

How the 70/15/15 split is made
------------------------------
StratifiedGroupKFold cuts the data into 20 folds of ~5 % each, keeping groups
intact and class mixes balanced. Folds 0-2 become test (15 %), folds 3-5
validation (15 %) and the remaining 14 folds training (70 %).

Outputs
-------
  data/interim/split.csv                 image_id, country, group_id, split
  results/data_audit/split_summary.csv   images and boxes per class per split
  results/data_audit/split_report.json   includes the leakage check

Usage
-----
    python -m src.data_prep.split
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import CLASS_CODES, DATA_AUDIT_DIR, INTERIM_DIR, SEED
from src.data_prep.dedup import popcount

N_FOLDS = 20
TEST_FOLDS, VAL_FOLDS = {0, 1, 2}, {3, 4, 5}
SPLITS = ["train", "val", "test"]


def make_strata(images: pd.DataFrame, boxes: pd.DataFrame, min_count: int = N_FOLDS) -> pd.Series:
    """Stratum label per image = country + rarest class present (or 'bg')."""
    freq = boxes.class_code.value_counts()
    rarity = {c: freq.get(c, 0) for c in CLASS_CODES}
    present = boxes.groupby("image_id").class_code.agg(lambda s: min(set(s), key=rarity.get))
    rarest = images.image_id.map(present).fillna("bg")
    strata = images.country + "|" + rarest
    counts = strata.value_counts()
    small = strata.map(counts) < min_count            # too rare to spread over 20 folds
    strata[small] = images.country[small] + "|other"
    return strata


def assign_splits(strata: pd.Series, groups: pd.Series, seed: int = SEED) -> np.ndarray:
    split = np.empty(len(strata), dtype=object)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)    # "least populated class" notice
        for fold, (_, idx) in enumerate(sgkf.split(np.zeros(len(strata)), strata, groups)):
            split[idx] = "test" if fold in TEST_FOLDS else "val" if fold in VAL_FOLDS else "train"
    return split


def leakage_check(df: pd.DataFrame, threshold: int) -> dict:
    """For every val/test image, the pHash distance to the most similar TRAIN image."""
    h = np.array([int(x, 16) for x in df.phash], dtype=np.uint64)
    train_h = h[(df.split == "train").to_numpy()]
    out = {}
    for name in ("val", "test"):
        hs = h[(df.split == name).to_numpy()]
        mins = np.concatenate([popcount(hs[s:s + 256, None] ^ train_h[None, :]).min(axis=1)
                               for s in range(0, len(hs), 256)])
        out[name] = {
            "images": int(len(hs)),
            f"closer_than_or_equal_threshold_{threshold}": int((mins <= threshold).sum()),
            "min_distance_to_train": int(mins.min()),
            "median_distance_to_train": float(np.median(mins)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Leakage-safe stratified group split")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    images = pd.read_csv(INTERIM_DIR / "images.csv")
    boxes = pd.read_csv(INTERIM_DIR / "boxes.csv")
    groups = pd.read_csv(INTERIM_DIR / "groups.csv")
    hashes = pd.read_csv(INTERIM_DIR / "hashes.csv", dtype=str)
    dedup = json.loads((DATA_AUDIT_DIR / "dedup_report.json").read_text())

    df = (images[images.status == "ok"][["image_id", "country"]]
          .merge(groups[["image_id", "group_id"]], on="image_id")
          .merge(hashes[["image_id", "md5", "phash"]], on="image_id"))

    # keep one copy of byte-identical files (first id in sorted order)
    df = df.sort_values("image_id")
    dup_mask = df.duplicated("md5", keep="first")
    dropped = df[dup_mask].image_id.tolist()
    df = df[~dup_mask].reset_index(drop=True)
    boxes = boxes[boxes.image_id.isin(df.image_id)]

    strata = make_strata(df, boxes)
    df["stratum"] = strata.values
    df["split"] = assign_splits(df.stratum, df.group_id, seed=args.seed)

    # ---- sanity checks ------------------------------------------------------------------
    groups_per_split = df.groupby("group_id").split.nunique()
    assert (groups_per_split == 1).all(), "a near-duplicate group was split across sets!"
    leak = leakage_check(df, dedup["threshold"])

    df[["image_id", "country", "group_id", "split"]].to_csv(INTERIM_DIR / "split.csv", index=False)

    # ---- summaries ----------------------------------------------------------------------
    b = boxes.merge(df[["image_id", "split"]], on="image_id")
    rows = []
    for s in SPLITS:
        part = df[df.split == s]
        pb = b[b.split == s]
        row = {"split": s, "images": len(part),
               "images_pct": round(100 * len(part) / len(df), 1),
               "background_images": int((~part.image_id.isin(pb.image_id)).sum()),
               "boxes": len(pb)}
        for c in CLASS_CODES:
            row[f"{c}_boxes"] = int((pb.class_code == c).sum())
            row[f"{c}_pct"] = round(100 * row[f"{c}_boxes"] / max(len(pb), 1), 1)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(DATA_AUDIT_DIR / "split_summary.csv", index=False)
    by_country = df.pivot_table(index="country", columns="split", values="image_id",
                                aggfunc="count")[SPLITS]

    report = {
        "seed": args.seed,
        "images_after_exact_dedup": int(len(df)),
        "exact_duplicates_dropped": dropped,
        "groups_split_across_sets": int((groups_per_split > 1).sum()),
        "leakage_check": leak,
        "images_per_country_per_split": by_country.to_dict(orient="index"),
    }
    (DATA_AUDIT_DIR / "split_report.json").write_text(json.dumps(report, indent=2, default=int))

    pd.set_option("display.width", 160)
    print(summary.to_string(index=False))
    print("\nImages per country per split:\n", by_country)
    print("\nLeakage check (pHash distance from val/test to nearest train image):")
    print(json.dumps(leak, indent=2))
    print(f"Exact duplicates dropped: {len(dropped)}")


if __name__ == "__main__":
    main()
