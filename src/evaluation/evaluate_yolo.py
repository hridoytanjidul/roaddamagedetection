"""
Phase 3 — Evaluate a trained YOLO model on the held-out TEST split.

Run it once per final model; the test split must not be used to choose
settings. While developing, use --split val.

What it measures (explained in docs/metrics_explained.md)
-----------------
* object level (Ultralytics validator, confidence >= 0.001, all IoU thresholds):
  precision, recall, F1, mAP@0.5, mAP@0.5:0.95, overall and per class,
  PR curve, F1/P/R-vs-confidence curves; confusion matrix at --conf (a second pass)
* image level ("does this image contain road damage?", at --conf):
  accuracy, precision, recall, F1, specificity; this backs the
  "damaged road section" idea used by the app
* leakage sensitivity: mAP on ALL test images vs. only those with no
  near-duplicate (pHash distance <= --leak-dist) in the training set
* F1-optimal confidence: the threshold that maximises mean F1, a sensible
  default --conf for deployment

Outputs  (results/evaluation/<name>/)
    metrics.json, per_class.csv, confusion_matrix.csv, image_level.json,
    leakage_check.json, and the Ultralytics plots (*.png)

Usage
-----
    python -m src.evaluation.evaluate_yolo --weights models/yolo26s_640/weights/best.pt --name yolo26s
    python -m src.evaluation.evaluate_yolo --weights ... --split val --limit 300 --out /tmp/check
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.config import CLASS_CODES, CLASS_NAMES, INTERIM_DIR, RESULTS_DIR, SEED, YOLO_DATASET_DIR
from src.data_prep.dedup import popcount
from src.inference.detector import auto_device

LABEL_NAMES = [CLASS_NAMES[c] for c in CLASS_CODES]


def split_images(split: str) -> list[Path]:
    return sorted((YOLO_DATASET_DIR / "images" / split).glob("*.jpg"))


def subset_yaml(images: list[Path], split: str, tmp: Path) -> Path:
    """A data.yaml whose `split` entry is a list file, so any subset can be evaluated."""
    lst = tmp / f"{split}_subset.txt"
    lst.write_text("\n".join(str(p.resolve()) for p in images) + "\n")
    data = {"path": str(YOLO_DATASET_DIR.resolve()), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": dict(enumerate(LABEL_NAMES))}
    data[split] = str(lst)
    y = tmp / f"{split}_subset.yaml"
    y.write_text(yaml.safe_dump(data, sort_keys=False))
    return y


def run_val(model, data_yaml: Path, split: str, args, out: Path, plots: bool):
    return model.val(data=str(data_yaml), split=split, imgsz=args.imgsz, batch=args.batch, conf=0.001,
                     iou=0.7, device=args.device, plots=plots, project=str(out.parent), name=out.name,
                     exist_ok=True, verbose=False)


def collect(m) -> dict:
    box = m.box
    p, r = float(box.mp), float(box.mr)
    mean_f1_curve = np.asarray(box.f1_curve).mean(0)
    best = int(mean_f1_curve.argmax())
    per_class = []
    for row in m.summary(decimals=4):
        per_class.append({"class": row["Class"], "images": int(row["Images"]),
                          "instances": int(row["Instances"]), "precision": row["Box-P"],
                          "recall": row["Box-R"], "f1": row["Box-F1"], "AP50": row["mAP50"],
                          "AP75": row["mAP75"], "AP50-95": row["mAP50-95"]})
    return {
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
        "mAP50": round(float(box.map50), 4), "mAP75": round(float(box.map75), 4),
        "mAP50-95": round(float(box.map), 4),
        "f1_optimal_confidence": round(float(np.asarray(box.px)[best]), 3),
        "f1_at_optimal_confidence": round(float(mean_f1_curve[best]), 4),
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
        "per_class": per_class,
    }


def confusion_at(model, data_yaml: Path, split: str, args, out: Path, tmp: Path) -> pd.DataFrame:
    """Confusion matrix at the deployment confidence (--conf), not at the 0.001 used for mAP.

    Ultralytics builds its confusion matrix at the validation run's own confidence threshold;
    at 0.001 almost every faint guess counts as a detection, so the matrix would be
    meaningless. A second pass at --conf gives the matrix a user of the app would see.
    Matching is one-to-one at IoU > 0.5 (Ultralytics 8.4)."""
    import shutil
    m = model.val(data=str(data_yaml), split=split, imgsz=args.imgsz, batch=args.batch, conf=args.conf, iou=0.7,
                  device=args.device, plots=True, project=str(tmp), name="cm", exist_ok=True, verbose=False)
    for png in ("confusion_matrix.png", "confusion_matrix_normalized.png"):
        if (tmp / "cm" / png).exists():
            shutil.copy(tmp / "cm" / png, out / png)
    cm = pd.DataFrame(m.confusion_matrix.matrix.astype(int),
                      index=[f"pred_{n}" for n in LABEL_NAMES + ["background"]],
                      columns=[f"true_{n}" for n in LABEL_NAMES + ["background"]])
    cm.to_csv(out / "confusion_matrix.csv")
    return cm


def image_level(model, images: list[Path], conf: float, args) -> dict:
    """Image-level 'damaged / not damaged' classification derived from the detector.
    Images are streamed one result at a time, so memory stays flat on an 8 GB laptop."""
    tp = fp = fn = tn = 0
    # A Python list as the source is loaded into memory completely and run as ONE batch
    # (4,195 images -> tens of GB). A .txt file with one path per line goes through the
    # file loader instead, which reads images lazily in batches of `batch`.
    lst = Path(tempfile.mkdtemp()) / "image_level.txt"
    lst.write_text("\n".join(str(p.resolve()) for p in images) + "\n")
    stream = model.predict(str(lst), conf=conf, imgsz=args.imgsz, device=args.device,
                           batch=16, stream=True, verbose=False)
    for path, res in tqdm(zip(images, stream), total=len(images), desc="image-level"):
        if Path(res.path).name != path.name:
            raise RuntimeError(f"result order mismatch: {res.path} vs {path}")
        label = YOLO_DATASET_DIR / "labels" / path.parent.name / f"{path.stem}.txt"
        truth = label.exists() and label.stat().st_size > 0
        pred = res.boxes is not None and len(res.boxes) > 0
        tp += truth and pred
        fp += (not truth) and pred
        fn += truth and not pred
        tn += (not truth) and not pred
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"confidence_threshold": conf, "images": n, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": round((tp + tn) / n, 4) if n else None, "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "specificity": round(tn / (tn + fp), 4) if tn + fp else None}


def free_memory() -> None:
    """Release what the previous validation pass left behind (important on 8 GB machines)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def nearest_train_distance(images: list[Path]) -> dict[str, int]:
    hashes = pd.read_csv(INTERIM_DIR / "hashes.csv", dtype=str).set_index("image_id")
    split = pd.read_csv(INTERIM_DIR / "split.csv")
    train_ids = split.loc[split.split == "train", "image_id"]
    th = np.array([int(hashes.at[i, "phash"], 16) for i in train_ids], dtype=np.uint64)
    ids = [p.stem for p in images]
    q = np.array([int(hashes.at[i, "phash"], 16) for i in ids], dtype=np.uint64)
    d = np.concatenate([popcount(q[s:s + 256, None] ^ th[None, :]).min(1) for s in range(0, len(q), 256)])
    return dict(zip(ids, d.tolist()))


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a YOLO model (test split by default)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", default=None, help="results folder name (default: weights' run folder)")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--conf", type=float, default=0.25, help="threshold for image-level metrics")
    # 8 = the borderline band found in Phase 1 (flags 10.6 % of test images);
    # 10 would flag 32.7 %, mostly look-alike scenes rather than true duplicates.
    ap.add_argument("--leak-dist", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="random subset for quick checks")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cm-only", action="store_true", help="only (re)compute the confusion matrix at --conf")
    ap.add_argument("--resume", action="store_true",
                    help="reuse the saved object-level metrics and leakage check; run only the missing steps")
    args = ap.parse_args()
    args.device = args.device or auto_device()

    from ultralytics import YOLO

    weights = Path(args.weights)
    name = args.name or (weights.parent.parent.name if weights.parent.name == "weights" else weights.stem)
    out = args.out or RESULTS_DIR / "evaluation" / name
    out.mkdir(parents=True, exist_ok=True)
    images = split_images(args.split)
    if args.limit:
        rng = np.random.default_rng(SEED)
        images = sorted(rng.choice(images, size=min(args.limit, len(images)), replace=False).tolist())
    model = YOLO(str(weights))
    if args.cm_only:
        with tempfile.TemporaryDirectory() as tmp:
            cm = confusion_at(model, subset_yaml(images, args.split, Path(tmp)), args.split, args, out, Path(tmp))
        print(f"Confusion matrix at confidence {args.conf}:\n{cm}\nSaved to {out}")
        return
    print(f"Evaluating {weights} on {len(images)} {args.split} images (device {args.device})")

    saved, leak_file = out / "metrics.json", out / "leakage_check.json"
    if args.resume and saved.exists() and leak_file.exists():
        prev = json.loads(saved.read_text())
        if prev.get("split") == args.split and prev.get("images") == len(images):
            base = {k: prev[k] for k in ("weights", "split", "images", "subset", "imgsz", "device")}
            metrics = {k: v for k, v in prev.items() if k not in base and k not in ("complete", "image_level", "leakage_check")}
            leak = json.loads(leak_file.read_text())
            print("Resuming: object-level metrics, confusion matrix and leakage check are already saved.")
            return finish(model, images, args, out, name, base, metrics, leak)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # 1) object-level metrics + plots
        data_yaml = subset_yaml(images, args.split, tmp)
        m = run_val(model, data_yaml, args.split, args, out, plots=True)
        metrics = collect(m)
        del m
        base = {"weights": str(weights), "split": args.split, "images": len(images),
                "subset": bool(args.limit), "imgsz": args.imgsz, "device": args.device}
        pd.DataFrame(metrics["per_class"]).to_csv(out / "per_class.csv", index=False)
        (out / "metrics.json").write_text(json.dumps({**base, **metrics, "complete": False}, indent=2))
        free_memory()
        confusion_at(model, data_yaml, args.split, args, out, tmp)
        free_memory()

        # 2) leakage sensitivity: drop images with a near-duplicate in train
        dist = nearest_train_distance(images)
        clean = [p for p in images if dist[p.stem] > args.leak_dist]
        leak = {"near_duplicate_distance": args.leak_dist, "all_images": len(images),
                "clean_images": len(clean), "removed": len(images) - len(clean),
                "mAP50_all": metrics["mAP50"], "mAP50-95_all": metrics["mAP50-95"]}
        if 0 < len(clean) < len(images):
            mc = collect(run_val(model, subset_yaml(clean, args.split, tmp), args.split, args,
                                 tmp / "clean_eval", plots=False))
            free_memory()
            leak.update({"mAP50_clean": mc["mAP50"], "mAP50-95_clean": mc["mAP50-95"],
                         "mAP50-95_difference": round(metrics["mAP50-95"] - mc["mAP50-95"], 4)})
        (out / "leakage_check.json").write_text(json.dumps(leak, indent=2))

    finish(model, images, args, out, name, base, metrics, leak)


def finish(model, images, args, out, name, base, metrics, leak) -> None:
    # 3) image-level damaged / not damaged
    img_level = image_level(model, images, args.conf, args)
    (out / "image_level.json").write_text(json.dumps(img_level, indent=2))

    result = {**base, **metrics, "image_level": img_level, "leakage_check": leak, "complete": True}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))

    print(f"\n=== {name} on {args.split} ({len(images)} images) ===")
    print(f"P {metrics['precision']:.3f}  R {metrics['recall']:.3f}  F1 {metrics['f1']:.3f}  "
          f"mAP50 {metrics['mAP50']:.3f}  mAP50-95 {metrics['mAP50-95']:.3f}  "
          f"(F1-optimal conf {metrics['f1_optimal_confidence']})")
    print(pd.DataFrame(metrics["per_class"]).to_string(index=False))
    print(f"image level @conf {args.conf}: accuracy {img_level['accuracy']}, F1 {img_level['f1']}")
    print(f"leakage check: {json.dumps(leak)}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
