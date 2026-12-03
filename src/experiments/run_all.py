"""
Run every Phase 9 experiment that needs only the trained model and the dataset (E2–E5),
then collect their summaries into results/experiments/SUMMARY.md.

    python -m src.experiments.run_all --weights models/yolo26s_640/weights/best.pt

Takes roughly 45–60 minutes on an Apple M1. E6 (counting) needs your own videos and manual
counts, so it is run separately (see src/experiments/e6_counting.py).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from src.experiments.common import EXP_DIR, check_output

EXPERIMENTS = ["e2_formats", "e3_imgsz", "e4_country", "e5_robustness"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E2–E5")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    ap.add_argument("--out", type=Path, default=None, help="parent folder (default results/experiments)")
    ap.add_argument("--limit", type=int, default=None, help="override every experiment's subset size (quick test)")
    args = ap.parse_args()
    root = args.out or EXP_DIR
    check_output(args.weights, root)

    done = []
    for name in args.only:
        cmd = [sys.executable, "-m", f"src.experiments.{name}", "--weights", args.weights, "--out", str(root / name)]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        print("\n$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        done.append(name)

    parts = [f"# Phase 9 experiments\n\nModel: `{args.weights}`. Generated {datetime.now():%Y-%m-%d %H:%M}.\n"]
    for name in EXPERIMENTS:
        md = root / name / "summary.md"
        if md.exists():
            parts.append(md.read_text().replace("# ", "## ", 1))
    (root / "SUMMARY.md").write_text("\n".join(parts))
    print(f"\nRan {', '.join(done)}. Summary: {root / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
