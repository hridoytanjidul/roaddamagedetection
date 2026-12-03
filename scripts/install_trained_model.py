"""
After a Kaggle training run finishes: download it, install it, evaluate it.

    python scripts/install_trained_model.py --model yolo26s
    python scripts/install_trained_model.py --model yolo11s --skip-download     # outputs already downloaded

Steps
  1. kaggle kernels output asrafi10/rdd-<model>-training  ->  results/kaggle/<model>_full/
  2. copy the run folder (weights/best.pt, results.csv, run_summary.json, plots) -> models/<model>_640/
  3. check that best.pt loads and has our 4 classes
  4. Phase 3: evaluate on the untouched TEST split + speed benchmark on this Mac
     -> results/evaluation/<model>/
  5. if both models are installed: training-curve comparison and model_comparison.csv

The web app picks up models/yolo26s_640/weights/best.pt automatically after a restart.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
KAGGLE = str(Path(PY).with_name("kaggle"))
USER = "asrafi10"


def run(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def find_run_dir(base: Path) -> Path:
    cands = [p.parent.parent for p in base.rglob("weights/best.pt") if "speedtest" not in str(p)]
    if not cands:
        raise SystemExit(f"No weights/best.pt found under {base}. Did the Kaggle run finish successfully?")
    return max(cands, key=lambda p: (p / "weights" / "best.pt").stat().st_mtime)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["yolo26s", "yolo11s"])
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    dl = ROOT / "results" / "kaggle" / f"{args.model}_full"
    if not args.skip_download:
        dl.mkdir(parents=True, exist_ok=True)
        run([KAGGLE, "kernels", "output", f"{USER}/rdd-{args.model}-training", "-p", str(dl), "-o"])

    src = find_run_dir(dl)
    dest = ROOT / "models" / f"{args.model}_640"
    if dest.exists():
        backup = dest.with_name(dest.name + ".previous")
        shutil.rmtree(backup, ignore_errors=True)
        dest.rename(backup)
        print(f"Kept the previous install as {backup.relative_to(ROOT)}")
    shutil.copytree(src, dest)
    best = dest / "weights" / "best.pt"
    print(f"Installed {src.relative_to(ROOT)} -> {dest.relative_to(ROOT)}")

    from ultralytics import YOLO
    names = YOLO(str(best)).names
    print("Model classes:", names)
    expected = {"longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"}
    if set(names.values()) != expected:
        raise SystemExit(f"Unexpected classes in {best}: {names}")

    summary = dest / "run_summary.json"
    if summary.exists():
        s = json.loads(summary.read_text())
        print("Training summary (validation split, best epoch):", json.dumps(s.get("val_metrics", s), indent=2)[:1500])

    if args.no_eval:
        return
    run([PY, "-m", "src.evaluation.evaluate_yolo", "--weights", str(best), "--name", args.model])
    run([PY, "-m", "src.evaluation.benchmark", "--weights", str(best), "--name", args.model])
    other = "yolo11s" if args.model == "yolo26s" else "yolo26s"
    if (ROOT / "models" / f"{other}_640" / "weights" / "best.pt").exists():
        run([PY, "-m", "src.evaluation.compare_runs", "--runs",
             f"yolo26s={ROOT / 'models' / 'yolo26s_640'}", f"yolo11s={ROOT / 'models' / 'yolo11s_640'}"])
    print("\nDone. Restart the web app to use the new model:  python -m backend --port 8010")


if __name__ == "__main__":
    main()
