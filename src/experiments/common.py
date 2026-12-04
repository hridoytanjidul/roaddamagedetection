"""
Shared helpers for the Phase 9 experiments.

Rules every experiment follows
* Deployment DECISIONS (input size, export format) are measured on the VALIDATION split.
  Analyses that only describe the final model (per country, robustness) use the TEST split.
* Subsets are drawn with a fixed seed (src.config.SEED), so every run sees the same images.
* Results from the 1-epoch development model never go into results/: `check_output` refuses
  unless --out points somewhere else. Thesis numbers must come from the trained model.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("YOLO_AUTOINSTALL", "False")     # never let Ultralytics pip-install packages mid-experiment

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, RESULTS_DIR, SEED
from src.evaluation.evaluate_yolo import collect, split_images, subset_yaml
from src.inference.detector import auto_device
from src.utils import md_table

EXP_DIR = RESULTS_DIR / "experiments"
STAND_IN = (MODELS_DIR / "stand_in").resolve()


def add_common_args(ap, split_default: str, limit_default: int | None, weights_required: bool = True) -> None:
    ap.add_argument("--weights", required=weights_required,
                    help="trained model, e.g. models/yolo26s_640/weights/best.pt")
    ap.add_argument("--split", default=split_default, choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=limit_default,
                    help=f"seeded random subset size (default {limit_default or 'all images'}; 0 = all)")
    ap.add_argument("--device", default=None, help="mps / cpu (default: auto)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/experiments/<name>)")


def check_output(weights: str | Path, out: Path) -> None:
    """Refuse to write development-model numbers into results/."""
    if Path(weights).resolve().is_relative_to(STAND_IN) and out.resolve().is_relative_to(RESULTS_DIR.resolve()):
        raise SystemExit("These are the 1-epoch development weights. Their numbers must not go into results/.\n"
                         "Pass --out to a scratch folder to test the pipeline, or use the trained best.pt.")


def pick_images(split: str, limit: int | None) -> list[Path]:
    images = split_images(split)
    if limit:
        rng = np.random.default_rng(SEED)
        images = sorted(rng.choice(images, size=min(limit, len(images)), replace=False).tolist())
    return images


def country_of(image: Path | str) -> str:
    return Path(image).stem.rsplit("_", 1)[0]


def evaluate(model, images: list[Path], split: str, imgsz: int = 640, device: str | None = None,
             half: bool = False, batch: int = 16, data_yaml: Path | None = None, rect: bool = True) -> dict:
    """Ultralytics validation on exactly these images; returns the metrics dict from evaluate_yolo.collect.
    Exported models (ONNX) have a fixed batch size of 1: pass batch=1 for them."""
    device = device or auto_device()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        y = data_yaml or subset_yaml(images, split, tmp)
        m = model.val(data=str(y), split=split, imgsz=imgsz, batch=batch, conf=0.001, iou=0.7, device=device,
                      half=half, rect=rect, plots=False, project=str(tmp), name="val", exist_ok=True, verbose=False)
        return collect(m)


def flat(metrics: dict, prefix: str = "") -> dict:
    """Overall numbers + per-class AP50-95 in one flat row (for CSV tables)."""
    row = {f"{prefix}{k}": metrics[k] for k in ("precision", "recall", "f1", "mAP50", "mAP50-95")}
    for pc in metrics["per_class"]:
        if pc["class"] != "all":
            row[f"{prefix}AP50-95_{pc['class']}"] = pc["AP50-95"]
    return row


def save(out: Path, rows: list[dict], meta: dict, summary_md: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    (out / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2, default=str))
    (out / "summary.md").write_text(summary_md)
    print(summary_md)
    print(f"\nSaved to {out}")


def meta_for(weights, split: str, images: list[Path], **extra) -> dict:
    import platform

    import torch
    import ultralytics
    from src.evaluation.benchmark import machine_name
    return {"weights": str(weights), "split": split, "images": len(images), "seed": SEED,
            "machine": machine_name(), "os": platform.platform(), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__, **extra}


def table(rows: list[dict], cols: list[str]) -> str:
    """Markdown table; cells with no value (e.g. AP of a class with no instances) show as '–'."""
    df = pd.DataFrame(rows)[cols].astype(object)
    return md_table(df.where(pd.notna(df), "–"))


def ns(**kw) -> SimpleNamespace:
    return SimpleNamespace(**kw)
