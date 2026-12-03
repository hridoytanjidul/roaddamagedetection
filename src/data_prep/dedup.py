"""
Step 3 — Find exact and near-duplicate images (the main data-leakage risk).

Why it matters
--------------
RDD images were captured from moving vehicles, so neighbouring frames can show
almost the same piece of road. If one frame lands in *train* and its near-twin
in *test*, the test score is inflated: the model has effectively seen the test
image already. This is called data leakage.

Method
------
* exact duplicates: identical file bytes (MD5 hash)
* near duplicates: perceptual hash (pHash, 64 bits). pHash summarises the
  coarse structure of an image, so two photos of the same scene give hashes
  that differ in only a few bits (the "Hamming distance").
  Pairs with distance <= --threshold are linked.
* linked images form a *group* (union-find). The split step keeps every group
  inside ONE split, so near-twins can never be separated.

Outputs
-------
  data/interim/hashes.csv                 image_id, md5, phash
  data/interim/groups.csv                 image_id, group_id, group_size, nn_dist
  results/data_audit/dedup_report.json
  results/figures/data/dedup_nn_distance_hist.png
  results/figures/data/dedup_pair_examples.png

Usage
-----
    python -m src.data_prep.dedup                    # hash + analyse + group
    python -m src.data_prep.dedup --threshold 8      # re-group with another threshold
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import DATA_AUDIT_DIR, DATA_FIG_DIR, INTERIM_DIR, PROJECT_ROOT, SEED
from src.plot_style import INK, apply_style, plt

STORE_PAIRS_UP_TO = 12          # keep pairs this close for analysis / figures
_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hash_image(rel_path: str) -> tuple[str, str]:
    path = PROJECT_ROOT / rel_path
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    with Image.open(path) as im:
        ph = str(imagehash.phash(im.convert("L"), hash_size=8))
    return md5, ph


def popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):                       # NumPy >= 2.0
        return np.bitwise_count(x).astype(np.uint8)
    return _POPCOUNT8[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1, dtype=np.uint8)


def pairwise_close(hashes: np.ndarray, max_dist: int, block: int = 256):
    """Nearest-neighbour distance per image and all pairs (i<j) with distance <= max_dist."""
    n = len(hashes)
    nn = np.full(n, 64, dtype=np.uint8)
    pi, pj, pd_ = [], [], []
    for s in tqdm(range(0, n, block), desc="pairwise Hamming"):
        d = popcount(hashes[s:s + block, None] ^ hashes[None, :])       # (block, n)
        rows = np.arange(s, min(s + block, n))
        d[np.arange(len(rows)), rows] = 64                               # ignore self
        nn[rows] = d.min(axis=1)
        r, c = np.nonzero(d <= max_dist)
        keep = rows[r] < c                                               # each pair once
        pi.append(rows[r][keep]); pj.append(c[keep]); pd_.append(d[r, c][keep])
    return nn, np.concatenate(pi), np.concatenate(pj), np.concatenate(pd_)


def union_find_groups(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(i, j):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(a) for a in range(n)])


def pair_figure(df, pi, pj, pdist, out, rng, per_bin=3):
    bins = [(0, 0), (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
    bins = [b for b in bins if ((pdist >= b[0]) & (pdist <= b[1])).any()]
    if not bins:
        return
    plt.rcParams["axes.grid"] = False
    fig, axes = plt.subplots(len(bins), per_bin * 2, figsize=(per_bin * 6, len(bins) * 2.4))
    axes = np.atleast_2d(axes)
    for r, (lo, hi) in enumerate(bins):
        idx = np.flatnonzero((pdist >= lo) & (pdist <= hi))
        chosen = rng.choice(idx, size=min(per_bin, len(idx)), replace=False)
        for k in range(per_bin):
            for side in range(2):
                ax = axes[r, k * 2 + side]
                ax.axis("off")
                if k >= len(chosen):
                    continue
                a = pi[chosen[k]] if side == 0 else pj[chosen[k]]
                img = cv2.imread(str(PROJECT_ROOT / df.image_path.iat[a]))
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{df.image_id.iat[a]}" + (f"\nd={pdist[chosen[k]]}" if side == 0 else ""),
                             fontsize=7)
        axes[r, 0].text(-0.15, 0.5, f"d {lo}-{hi}", transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=10, weight="bold")
    fig.suptitle("Image pairs by pHash Hamming distance (left/right = one pair)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact and near-duplicate detection")
    ap.add_argument("--threshold", type=int, default=6,
                    help="pHash Hamming distance at or below which two images are near-duplicates")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--rehash", action="store_true", help="recompute hashes even if cached")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    images = pd.read_csv(INTERIM_DIR / "images.csv")
    df = images[images.status == "ok"].reset_index(drop=True)

    cache = INTERIM_DIR / "hashes.csv"
    if cache.exists() and not args.rehash:
        hashes = pd.read_csv(cache, dtype=str)
        if set(hashes.image_id) != set(df.image_id):
            hashes = None
    else:
        hashes = None
    if hashes is None:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            res = list(tqdm(pool.map(hash_image, df.image_path, chunksize=64),
                            total=len(df), desc="hash images"))
        hashes = pd.DataFrame({"image_id": df.image_id, "md5": [r[0] for r in res],
                               "phash": [r[1] for r in res]})
        hashes.to_csv(cache, index=False)
    df = df.merge(hashes, on="image_id")

    h = np.array([int(x, 16) for x in df.phash], dtype=np.uint64)
    nn, pi, pj, pdist = pairwise_close(h, STORE_PAIRS_UP_TO)

    # exact duplicates (same bytes)
    md5_groups = df.groupby("md5").image_id.apply(list)
    exact = [g for g in md5_groups if len(g) > 1]

    # sequential-neighbour analysis: are consecutively numbered images more similar?
    seq_d, rand_d = [], []
    for _, g in df.sort_values("image_id").groupby("country"):
        idx = g.index.to_numpy()
        if len(idx) > 1:
            seq_d.append(popcount(h[idx[:-1]] ^ h[idx[1:]]))
            rand_d.append(popcount(h[idx] ^ h[rng.permutation(idx)]))
    seq_d, rand_d = np.concatenate(seq_d), np.concatenate(rand_d)

    link = pdist <= args.threshold
    roots = union_find_groups(len(df), pi[link], pj[link])
    df["group_id"] = pd.factorize(roots)[0]
    df["group_size"] = df.groupby("group_id").image_id.transform("size")
    df["nn_dist"] = nn
    df[["image_id", "country", "group_id", "group_size", "nn_dist"]].to_csv(
        INTERIM_DIR / "groups.csv", index=False)

    sizes = df.drop_duplicates("group_id").group_size
    cross_country = int((df.country.to_numpy()[pi[link]] != df.country.to_numpy()[pj[link]]).sum())
    report = {
        "images": int(len(df)),
        "threshold": args.threshold,
        "exact_duplicate_sets": len(exact),
        "exact_duplicate_examples": exact[:10],
        "near_duplicate_pairs_at_threshold": int(link.sum()),
        "near_duplicate_pairs_cross_country": cross_country,
        "images_with_a_near_duplicate": int((df.group_size > 1).sum()),
        "groups": int(len(sizes)),
        "largest_group": int(sizes.max()),
        "group_size_counts": {str(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
        "nn_distance_counts": {str(k): int(v) for k, v in
                               pd.Series(nn).value_counts().sort_index().items() if k <= 20},
        "sequential_neighbour_median_distance": float(np.median(seq_d)),
        "random_pair_median_distance": float(np.median(rand_d)),
        "sequential_pairs_within_threshold_pct": round(100 * float((seq_d <= args.threshold).mean()), 2),
        "per_country_images_with_near_duplicate":
            {c: int(v) for c, v in df[df.group_size > 1].groupby("country").size().items()},
    }
    (DATA_AUDIT_DIR / "dedup_report.json").write_text(json.dumps(report, indent=2))

    DATA_FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(nn, bins=np.arange(0, 34) - 0.5, color="#2a78d6")
    axes[0].axvline(args.threshold + 0.5, color=INK, ls="--", lw=1.2)
    axes[0].annotate(f"threshold = {args.threshold}", (args.threshold + 0.8, 0.95),
                     xycoords=("data", "axes fraction"), fontsize=9, color=INK)
    axes[0].set(title="Distance from each image to its most similar image",
                xlabel="pHash Hamming distance (bits of 64)", ylabel="images")
    axes[1].hist([seq_d, rand_d], bins=np.arange(0, 50, 2), label=["consecutive file ids", "random pairs"],
                 color=["#2a78d6", "#eb6834"])
    axes[1].set(title="Consecutive vs random image pairs", xlabel="pHash Hamming distance", ylabel="pairs")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(DATA_FIG_DIR / "dedup_nn_distance_hist.png", dpi=120)
    plt.close(fig)
    pair_figure(df, pi, pj, pdist, DATA_FIG_DIR / "dedup_pair_examples.png", rng)

    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, (dict, list))}, indent=2))
    print("Group sizes:", report["group_size_counts"])
    print(f"Figures written to {DATA_FIG_DIR}")


if __name__ == "__main__":
    main()
