"""
Phase 2 — Train a YOLO object detector on the prepared RDD2022 dataset.

Transfer learning, in plain words
---------------------------------
We start from weights pre-trained on COCO (a large dataset of 80 everyday
object classes). The early layers already know edges, textures and shapes.
Ultralytics swaps the 80-class output head for a new 4-class head (read from
data.yaml), and the whole network is then fine-tuned on road damage.
That needs far less data and GPU time than training from scratch.

What the training minimises (the loss)
--------------------------------------
* box loss: 1 - CIoU between predicted and true boxes (overlap + centre
  distance + aspect ratio), weight 7.5
* cls loss: binary cross-entropy on the four class scores, weight 0.5
* dfl loss: YOLO11 uses Distribution Focal Loss to refine box edges; YOLO26 is
  "DFL-free" and uses an L1 edge loss in this slot (weight 1.5)
* YOLO26 also trains a one-to-one head next to the usual one-to-many head,
  which is what lets it skip NMS (duplicate-box removal) at inference time.

Other settings: optimizer "auto" (Ultralytics picks MuSGD, lr0 0.01, when there
are more than 10k iterations, which is our case; otherwise AdamW), 3 warm-up
epochs, mixed precision (AMP), early stopping after --patience epochs without
validation improvement, and best.pt / last.pt saved every epoch.
The augmentation policy comes from configs/augmentation.yaml.

The TEST split is not touched here. Only train and val are used, so the test
score in Phase 3 stays an unbiased estimate.

Usage (from the project root)
-----
  # 2-minute smoke test on any machine
  python -m src.training.train_yolo --model yolo26n.pt --epochs 1 --fraction 0.01 --imgsz 320 --batch 8

  # full run on Kaggle (two T4 GPUs)
  python -m src.training.train_yolo --model yolo26s.pt --epochs 100 --batch 32 --device 0,1 \
         --project /kaggle/working/runs --name yolo26s_640

  # continue a run that was interrupted
  python -m src.training.train_yolo --resume /kaggle/working/runs/yolo26s_640/weights/last.pt
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import pandas as pd
import yaml

from src.config import CONFIGS_DIR, PROJECT_ROOT, SEED


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        return ",".join(str(i) for i in range(n)) if n > 1 else "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def summarise(save_dir: Path, args: argparse.Namespace, device: str, wall_s: float) -> dict:
    """Collect the facts about a finished run into run_summary.json (validation metrics only)."""
    import torch
    import ultralytics

    res = pd.read_csv(save_dir / "results.csv")
    res.columns = [c.strip() for c in res.columns]
    m50, m5095 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
    best = res.loc[res[m5095].idxmax()]
    epoch_times = res["time"].diff().fillna(res["time"].iloc[0]) if "time" in res else None
    sec_per_epoch = float(epoch_times.median()) if epoch_times is not None else wall_s / len(res)

    summary = {
        "model": args.resume or args.model, "run_dir": str(save_dir),
        "speed_test": bool(args.speed_test),
        "epochs_requested": args.epochs, "epochs_completed": int(len(res)),
        "stopped_early": bool(len(res) < args.epochs),
        "best_epoch_by_val_mAP50-95": int(best["epoch"]),
        "val_metrics_at_best_epoch": {
            "precision": round(float(best["metrics/precision(B)"]), 4),
            "recall": round(float(best["metrics/recall(B)"]), 4),
            "mAP50": round(float(best[m50]), 4),
            "mAP50-95": round(float(best[m5095]), 4),
        },
        "seconds_per_epoch_median": round(sec_per_epoch, 1),
        "wall_clock_hours": round(wall_s / 3600, 3),
        "settings": {k: getattr(args, k) for k in
                     ("imgsz", "batch", "patience", "optimizer", "fraction", "seed", "workers")},
        "device": device,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "ultralytics": ultralytics.__version__},
        "note": "Metrics are on the VALIDATION split. Test-set evaluation happens in Phase 3.",
    }
    if args.budget_hours:
        summary["epochs_that_fit_budget"] = int(math.floor(args.budget_hours * 3600 / sec_per_epoch))
    (save_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train YOLO on RDD2022",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--model", default="yolo26s.pt", help="pretrained weights, e.g. yolo26s.pt, yolo11s.pt")
    ap.add_argument("--data", default=str(CONFIGS_DIR / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20, help="early-stopping patience (epochs)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="TOTAL batch size across all GPUs")
    ap.add_argument("--device", default=None, help="'0', '0,1', 'mps' or 'cpu' (default: auto)")
    ap.add_argument("--workers", type=int, default=4, help="data-loading processes per GPU")
    ap.add_argument("--optimizer", default="auto")
    ap.add_argument("--fraction", type=float, default=1.0, help="use only this fraction of train images")
    ap.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "train"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--budget-hours", type=float, default=None,
                    help="report how many epochs of this speed fit in N hours")
    ap.add_argument("--speed-test", action="store_true",
                    help="train exactly 1 epoch WITH mosaic (like a normal epoch) to measure speed")
    ap.add_argument("--resume", default=None, help="path to last.pt of an interrupted run")
    args = ap.parse_args()

    from ultralytics import YOLO

    t0 = time.time()
    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
        device = "resumed"
    else:
        aug = yaml.safe_load((CONFIGS_DIR / "augmentation.yaml").read_text())
        if args.speed_test:
            # A 1-epoch run would otherwise fall inside the final "close_mosaic" epochs
            # and skip mosaic, making it faster than a typical epoch.
            args.epochs, aug["close_mosaic"] = 1, 0
        device = args.device or pick_device()
        name = args.name or f"{Path(args.model).stem}_{args.imgsz}"
        print(f"Training {args.model} on {device} | epochs={args.epochs} batch={args.batch} "
              f"imgsz={args.imgsz} | augmentation from configs/augmentation.yaml")
        model = YOLO(args.model)
        model.train(
            data=args.data, epochs=args.epochs, patience=args.patience, imgsz=args.imgsz,
            batch=args.batch, device=device, workers=args.workers, optimizer=args.optimizer,
            fraction=args.fraction, project=args.project, name=name, seed=args.seed,
            deterministic=True, pretrained=True, amp=True, plots=True, val=True, **aug,
        )
    save_dir = Path(model.trainer.save_dir)
    summary = summarise(save_dir, args, device, time.time() - t0)
    print("\n=== run summary (validation split) ===")
    print(json.dumps(summary, indent=2))
    print(f"\nBest weights: {save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
