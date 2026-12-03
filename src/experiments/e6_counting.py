"""
E6 — Counting accuracy on real video: per-frame sums vs. tracking vs. a person counting.

Needs YOUR OWN road videos and a manual count for each. Watch the video and count every
damage instance once per type, then run:

    python -m src.experiments.e6_counting --weights models/yolo26s_640/weights/best.pt \\
        --video drive1.mp4 --manual D00=12 D10=4 D20=2 D40=7

Each run appends rows to results/experiments/e6_counting/results.csv (one row per video and
damage type), so several videos build up one table.

What is compared, per damage type
  manual            the person's count (the reference)
  per_frame_sum     detections added up over all frames: counts one pothole many times
  tracked_k         tracked instances seen in at least k frames (k = 1, 3, 5, 10); the app uses k = 3
Error = count − manual. A good counter has errors close to 0.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

from src.config import CLASS_CODES
from src.experiments.common import EXP_DIR, check_output

KS = (1, 3, 5, 10)


def parse_manual(items: list[str]) -> dict[str, int]:
    out = {c: 0 for c in CLASS_CODES}
    for it in items:
        code, _, n = it.partition("=")
        code = code.strip().upper()
        if code not in out or not n.strip().isdigit():
            raise SystemExit(f"--manual takes CODE=NUMBER pairs, e.g. D40=7 (got {it!r})")
        out[code] = int(n)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E6: counting accuracy on video")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--manual", nargs="+", required=True, help="manual counts, e.g. D00=12 D10=4 D20=2 D40=7")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or EXP_DIR / "e6_counting"
    check_output(args.weights, out)
    manual = parse_manual(args.manual)

    from src.inference.detector import Detector
    from src.inference.video import process_video

    det = Detector(args.weights, conf=args.conf)
    with tempfile.TemporaryDirectory() as tmp:
        s = process_video(det, str(args.video), Path(tmp), stride=args.stride, track=True, min_hits=1)
        with open(Path(tmp) / "unique_damage.csv") as f:
            tracks = list(csv.DictReader(f))

    rows = []
    for c in CLASS_CODES:
        row = {"video": args.video.name, "class": c, "manual": manual[c],
               "per_frame_sum": s["detections_summed_over_frames"][c]}
        for k in KS:
            row[f"tracked_k{k}"] = sum(1 for t in tracks if t["class_code"] == c and int(t["frames_seen"]) >= k)
        for key in ["per_frame_sum"] + [f"tracked_k{k}" for k in KS]:
            row[f"error_{key}"] = row[key] - manual[c]
        rows.append(row)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    (out / f"{args.video.stem}_summary.json").write_text(json.dumps(
        {"weights": args.weights, "conf": args.conf, "stride": args.stride, "video_summary": s,
         "manual": manual, "tracks_by_frames_seen": Counter(int(t["frames_seen"]) for t in tracks)}, indent=2))
    for r in rows:
        print({k: r[k] for k in ("class", "manual", "per_frame_sum", "tracked_k3")})
    print(f"\nAppended {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
