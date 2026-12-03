"""
Phase 4 — Detect road damage in a video, frame by frame, and export the result.

Each frame is passed through the detector with object TRACKING (ByteTrack), so
the same pothole keeps one id across frames and is counted once (see
src/inference/counting.py).

Usage (from the project root)
-----
    python -m src.inference.video drive.mp4
    python -m src.inference.video drive.mp4 --stride 2        # process every 2nd frame (faster)
    python -m src.inference.video drive.mp4 --no-track        # per-frame detection only

Outputs  (media/results/videos/<video>_<timestamp>/)
    <video>_det.mp4      processed video: boxes, class, confidence, live counts
    detections.csv       one row per detection per processed frame
                         (frame, time_s, track_id, class, confidence, box)
    unique_damage.csv    one row per counted damage instance (track): first and last frame seen
    summary.json         unique counts per class, frames, processing speed
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
from tqdm import tqdm

from src.config import CLASS_CODES, CLASS_NAMES, MEDIA_RESULTS_DIR
from src.inference.counting import UniqueCounter
from src.inference.detector import Detector, add_detector_args, detector_from_args
from src.inference.drawing import draw_hud
from src.inference.video_io import open_source, open_writer, source_fps

CSV_FIELDS = ["frame", "time_s", "track_id", "class_code", "class_name", "confidence", "x1", "y1", "x2", "y2"]


def hud_lines(counter: UniqueCounter, dets, track: bool, frame_idx: int, total: int, fps: float):
    now = Detector.counts(dets)
    lines = [f"frame {frame_idx}/{total}   {fps:4.1f} FPS"]
    if track:
        uniq = counter.counts()
        lines += [f"{c} {CLASS_NAMES[c].replace('_', ' ')}: {uniq[c]} total ({now[c]} now)" for c in CLASS_CODES]
    else:
        lines += [f"{c} {CLASS_NAMES[c].replace('_', ' ')}: {now[c]} in frame" for c in CLASS_CODES]
    return lines, [None] + CLASS_CODES


def process_video(det: Detector, source: str, out_dir: Path, stride: int = 1, track: bool = True,
                  min_hits: int = 3, max_frames: int | None = None, progress=None) -> dict:
    """Process a whole video. `progress`, if given, is called as progress(frames_read, total_frames)
    every few frames (the web app uses it for its progress bar)."""
    cap = open_source(source)
    fps_in = source_fps(cap)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    name = Path(str(source)).stem
    writer, codec = open_writer(out_dir / f"{name}_det.mp4", fps_in / stride, (w, h))
    counter = UniqueCounter(min_hits=min_hits)
    det.reset_tracker()

    rows, idx, processed, fps_ema = [], -1, 0, 0.0
    t_start = time.perf_counter()
    bar = tqdm(total=total or None, unit="frame", desc=f"video {name}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        bar.update(1)
        if progress and idx % 10 == 0:
            progress(idx, total)
        if idx % stride:
            continue
        if max_frames and processed >= max_frames:
            break
        t0 = time.perf_counter()
        dets = det.track(frame) if track else det.predict(frame)
        if track:
            counter.update(dets, idx)
        dt = time.perf_counter() - t0
        fps_ema = (1 / dt) if fps_ema == 0 else 0.9 * fps_ema + 0.1 / dt
        lines, sw = hud_lines(counter, dets, track, idx, total, fps_ema)
        writer.write(draw_hud(det.annotate(frame, dets), lines, sw))
        t_s = round(idx / fps_in, 3)
        rows += [{"frame": idx, "time_s": t_s, **{k: v for k, v in d.to_dict().items()
                                                  if k in CSV_FIELDS}} for d in dets]
        processed += 1
    bar.close()
    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t_start

    with open(out_dir / "detections.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    if track:
        with open(out_dir / "unique_damage.csv", "w", newline="") as f:
            table = counter.track_table()
            wr = csv.DictWriter(f, fieldnames=["track_id", "class_code", "frames_seen", "first_frame",
                                               "last_frame", "best_confidence"])
            wr.writeheader()
            wr.writerows(table)

    per_frame_sum = {c: sum(1 for r in rows if r["class_code"] == c) for c in CLASS_CODES}
    summary = {
        "source": str(source), "weights": str(det.weights), "conf": det.conf, "device": det.device,
        "resolution": [w, h], "source_fps": round(fps_in, 2), "stride": stride,
        "frames_read": idx + 1, "frames_processed": processed,
        "processing_fps": round(processed / elapsed, 2) if elapsed else None,
        "tracking": track, "min_hits": min_hits if track else None,
        "unique_damage_counts": counter.counts() if track else None,
        "detections_summed_over_frames": per_frame_sum,
        "output_video": str(out_dir / f"{name}_det.mp4"), "video_codec": codec,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Road damage detection on a video")
    ap.add_argument("video", help="video file path or stream URL")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--stride", type=int, default=1, help="process every N-th frame")
    ap.add_argument("--no-track", action="store_true", help="disable tracking / unique counting")
    ap.add_argument("--min-hits", type=int, default=3, help="frames a track needs before it is counted")
    ap.add_argument("--max-frames", type=int, default=None)
    add_detector_args(ap)
    args = ap.parse_args()

    det = detector_from_args(args)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or MEDIA_RESULTS_DIR / "videos" / f"{Path(args.video).stem}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    s = process_video(det, args.video, out_dir, args.stride, not args.no_track, args.min_hits, args.max_frames)
    print(json.dumps(s, indent=2))
    print(f"\nOutputs saved in {out_dir}")


if __name__ == "__main__":
    main()
