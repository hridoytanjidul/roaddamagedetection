"""
Compare trained models side by side.

Inputs
------
* each training run folder (results.csv, run_summary.json), downloaded from Kaggle
* each model's evaluation folder, results/evaluation/<name>/ (metrics.json and
  benchmark_*.json), produced by evaluate_yolo.py and benchmark.py

Outputs
-------
  results/figures/training/training_curves.png   losses and validation mAP per epoch
  results/evaluation/model_comparison.csv / .md  test metrics, size and speed in one table

Usage
-----
    python -m src.evaluation.compare_runs --runs yolo26s=models/yolo26s_640 yolo11s=models/yolo11s_640
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import RESULTS_DIR
from src.plot_style import INK_2, apply_style, plt
from src.utils import md_table

MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # fixed order, never cycled


def load_run(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    return df


def curves_figure(runs: dict[str, pd.DataFrame], out: Path) -> None:
    apply_style()
    panels = [("train/box_loss", "Training box loss", False), ("train/cls_loss", "Training class loss", False),
              ("metrics/mAP50(B)", "Validation mAP@0.5", True), ("metrics/mAP50-95(B)", "Validation mAP@0.5:0.95", True)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (col, title, higher_better) in zip(axes.ravel(), panels):
        for (name, df), color in zip(runs.items(), MODEL_COLORS):
            if col not in df:
                continue
            ax.plot(df["epoch"], df[col], color=color, lw=2, label=name)
            if higher_better:
                i = df[col].idxmax()
                ax.plot(df.at[i, "epoch"], df.at[i, col], "o", ms=8, color=color, mec="white", mew=2)
                ax.annotate(f"{df.at[i, col]:.3f}", (df.at[i, "epoch"], df.at[i, col]),
                            xytext=(4, 6), textcoords="offset points", fontsize=8, color=INK_2)
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Training curves (dots = best validation epoch)", x=0.01, ha="left", fontsize=12, weight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def summary_row(name: str, run_dir: Path) -> dict:
    row = {"model": name}
    rs = run_dir / "run_summary.json"
    if rs.exists():
        s = json.loads(rs.read_text())
        row.update({"epochs_completed": s["epochs_completed"], "best_epoch": s["best_epoch_by_val_mAP50-95"],
                    "val_mAP50-95": s["val_metrics_at_best_epoch"]["mAP50-95"],
                    "train_hours": s["wall_clock_hours"]})
    ev = RESULTS_DIR / "evaluation" / name
    if (ev / "metrics.json").exists():
        m = json.loads((ev / "metrics.json").read_text())
        row.update({"test_P": m["precision"], "test_R": m["recall"], "test_F1": m["f1"],
                    "test_mAP50": m["mAP50"], "test_mAP50-95": m["mAP50-95"],
                    "F1_optimal_conf": m["f1_optimal_confidence"],
                    "image_accuracy": m["image_level"]["accuracy"], "image_F1": m["image_level"]["f1"]})
        if "mAP50-95_clean" in m["leakage_check"]:
            row["test_mAP50-95_no_near_dups"] = m["leakage_check"]["mAP50-95_clean"]
    for b in sorted(ev.glob("benchmark_*.json")):
        bj = json.loads(b.read_text())
        row.update({"params_M": bj["parameters_M"], "GFLOPs": bj["GFLOPs"]})
        for r in bj["results"]:
            row[f"{r['device']}_ms"] = r["median_ms"]
            row[f"{r['device']}_FPS"] = r["fps_from_median"]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare trained models")
    ap.add_argument("--runs", nargs="+", required=True, help="name=path/to/run_folder ...")
    ap.add_argument("--fig", type=Path, default=RESULTS_DIR / "figures" / "training" / "training_curves.png")
    ap.add_argument("--table", type=Path, default=RESULTS_DIR / "evaluation" / "model_comparison.csv")
    args = ap.parse_args()

    pairs = dict(r.split("=", 1) for r in args.runs)
    runs = {n: load_run(Path(p)) for n, p in pairs.items()}
    curves_figure(runs, args.fig)
    table = pd.DataFrame([summary_row(n, Path(p)) for n, p in pairs.items()])
    args.table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.table, index=False)
    args.table.with_suffix(".md").write_text(md_table(table) + "\n")
    print(table.T.to_string(header=False))
    print(f"\nSaved {args.fig} and {args.table}")


if __name__ == "__main__":
    main()
