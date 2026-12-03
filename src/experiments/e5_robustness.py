"""
E5 — Robustness: how much accuracy is lost in bad conditions?

Real roads are inspected at dusk, in rain, through a dirty windscreen, from a shaking car and
with cheap cameras. RDD2022 is mostly daylight. This experiment applies SYNTHETIC corruptions to
a fixed subset of TEST images, at three strengths, and measures the drop in mAP:

  low_light     darker image, lower contrast, plus sensor noise
  motion_blur   linear blur along the driving direction (length relative to image width)
  fog           haze that is denser towards the top of the image (further away)
  rain          semi-transparent slanted streaks, slightly darker scene
  jpeg          heavy JPEG compression (cheap cameras, video streaming)
  noise         Gaussian sensor noise

Synthetic corruptions are an approximation of real conditions, not a replacement for them;
report them as such. Each image's corruption uses a fixed random seed, so runs are repeatable.
The 'clean' row goes through the same pipeline (re-saved as JPEG quality 95), so the only
difference between rows is the corruption.

    python -m src.experiments.e5_robustness --weights models/yolo26s_640/weights/best.pt
    python -m src.experiments.e5_robustness --preview-only        # just the example figure
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.config import CLASS_CODES, CLASS_NAMES, YOLO_DATASET_DIR
from src.experiments.common import EXP_DIR, add_common_args, check_output, evaluate, meta_for, pick_images, save, table

SEVERITIES = (1, 2, 3)


def _rng(stem: str, name: str, sev: int) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{stem}|{name}|{sev}".encode()))


def low_light(img, sev, rng):
    f = (0.55, 0.38, 0.25)[sev - 1]
    x = (img.astype(np.float32) / 255.0) ** 1.3 * f * 255.0
    x += rng.normal(0, (3, 5, 8)[sev - 1], img.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def motion_blur(img, sev, rng):
    k = max(3, int(round(img.shape[1] * (0.008, 0.016, 0.028)[sev - 1])) | 1)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    angle = rng.uniform(-15, 15) + 90             # mostly vertical: the road moves towards the camera
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    return cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-6))


def fog(img, sev, rng):
    a = (0.3, 0.5, 0.65)[sev - 1]
    h = img.shape[0]
    depth = (1.0 - 0.6 * np.linspace(0, 1, h, dtype=np.float32))[:, None, None]   # denser at the top
    alpha = a * depth
    return np.clip(img * (1 - alpha) + 205 * alpha, 0, 255).astype(np.uint8)


def rain(img, sev, rng):
    h, w = img.shape[:2]
    out = (img.astype(np.float32) * (0.9, 0.82, 0.75)[sev - 1])
    layer = np.zeros((h, w), np.float32)
    n = int(w * h * (0.0006, 0.0012, 0.002)[sev - 1])
    slant = rng.uniform(-0.25, 0.25)
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        length = rng.uniform(0.02, 0.05) * h
        cv2.line(layer, (int(x), int(y)), (int(x + slant * length), int(y + length)), 1.0, 1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)[..., None]
    return np.clip(out * (1 - 0.6 * layer) + 225 * 0.6 * layer, 0, 255).astype(np.uint8)


def jpeg(img, sev, rng):
    q = (30, 15, 8)[sev - 1]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def noise(img, sev, rng):
    s = (10, 20, 35)[sev - 1]
    return np.clip(img.astype(np.float32) + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)


CORRUPTIONS = {"low_light": low_light, "motion_blur": motion_blur, "fog": fog, "rain": rain,
               "jpeg": jpeg, "noise": noise}


def build_set(images: list[Path], split: str, root: Path, name: str | None, sev: int) -> Path:
    """Write the (corrupted) images + their labels in YOLO layout; return a data.yaml."""
    img_dir, lab_dir = root / "images" / "test", root / "labels" / "test"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    for p in images:
        img = cv2.imread(str(p))
        if name:
            img = CORRUPTIONS[name](img, sev, _rng(p.stem, name, sev))
        cv2.imwrite(str(img_dir / p.name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lab = YOLO_DATASET_DIR / "labels" / split / f"{p.stem}.txt"
        if lab.exists():
            shutil.copy(lab, lab_dir / lab.name)
    y = root / "data.yaml"
    y.write_text(yaml.safe_dump({"path": str(root), "train": "images/test", "val": "images/test",
                                 "test": "images/test",
                                 "names": dict(enumerate(CLASS_NAMES[c] for c in CLASS_CODES))}))
    return y


def _n_boxes(image: Path, split: str) -> int:
    lab = YOLO_DATASET_DIR / "labels" / split / f"{image.stem}.txt"
    return len(lab.read_text().split("\n")) if lab.exists() else 0


def preview(image: Path, path: Path) -> None:
    import matplotlib.pyplot as plt
    from src.plot_style import apply_style
    apply_style()
    img = cv2.imread(str(image))
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.0), layout="constrained")
    tiles = [("clean", img)] + [(f"{n.replace('_', ' ')} (strength 2)", f(img, 2, _rng(image.stem, n, 2)))
                                for n, f in CORRUPTIONS.items()]
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, im) in zip(axes.flat, tiles):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9, fontweight="normal")
    fig.suptitle(f"E5 synthetic corruptions, example test image {image.stem}", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="E5: robustness to synthetic corruptions")
    add_common_args(ap, split_default="test", limit_default=1000, weights_required=False)
    ap.add_argument("--corruptions", nargs="+", default=list(CORRUPTIONS), choices=list(CORRUPTIONS))
    ap.add_argument("--preview-only", action="store_true")
    args = ap.parse_args()
    out = args.out or EXP_DIR / "e5_robustness"
    images = pick_images(args.split, args.limit)
    out.mkdir(parents=True, exist_ok=True)
    preview(max(images, key=lambda p: _n_boxes(p, args.split)), out / "e5_examples.png")
    if args.preview_only:
        print(f"Saved {out / 'e5_examples.png'}")
        return
    if not args.weights:
        raise SystemExit("--weights is required (or use --preview-only)")
    check_output(args.weights, out)

    from ultralytics import YOLO
    model = YOLO(args.weights)
    rows = []
    jobs = [(None, 0)] + [(n, s) for n in args.corruptions for s in SEVERITIES]
    for name, sev in jobs:
        label = name or "clean"
        print(f"\n=== {label} {sev or ''} ===")
        with tempfile.TemporaryDirectory() as tmp:
            y = build_set(images, args.split, Path(tmp), name, sev)
            m = evaluate(model, images, "test", device=args.device, data_yaml=y)
        rows.append({"corruption": label, "strength": sev, "mAP50": m["mAP50"], "mAP50-95": m["mAP50-95"],
                     "recall": m["recall"], "precision": m["precision"]})
    clean = rows[0]["mAP50-95"]
    for r in rows:
        r["mAP50-95_relative_drop_pct"] = round(100 * (clean - r["mAP50-95"]) / clean, 1) if clean else None

    md = (f"# E5 — robustness to synthetic corruptions\n\n{args.split} split, {len(images)} images. "
          "Strength 0 = clean (same pipeline, no corruption). Synthetic conditions approximate real ones; "
          "they do not replace a field test.\n\n"
          + table(rows, ["corruption", "strength", "mAP50", "mAP50-95", "mAP50-95_relative_drop_pct", "recall"]) + "\n")
    save(out, rows, meta_for(args.weights, args.split, images), md)
    plot(rows, out / "e5_robustness.png")


def plot(rows, path: Path) -> None:
    import matplotlib.pyplot as plt
    from src.plot_style import INK, INK_2, MUTED, apply_style
    apply_style()
    clean = rows[0]["mAP50-95"]
    names = [n for n in CORRUPTIONS if any(r["corruption"] == n for r in rows)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharey=True)
    top = max(r["mAP50-95"] for r in rows) * 1.15
    for ax, n in zip(axes.flat, names):
        pts = [(0, clean)] + [(r["strength"], r["mAP50-95"]) for r in rows if r["corruption"] == n]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", markersize=5, color=INK)
        ax.axhline(clean, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_title(n.replace("_", " "))
        ax.set_xticks([0, 1, 2, 3])
        ax.set_ylim(0, top)
        last = pts[-1]
        ax.annotate(f"{last[1]:.3f}", last, xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=8, color=INK_2)
        ax.set_xlim(-0.3, 3.4)
    for ax in axes[1]:
        ax.set_xlabel("strength (0 = clean)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mAP@0.5:0.95")
    fig.suptitle("E5: accuracy under synthetic bad conditions (dashed line = clean images)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
