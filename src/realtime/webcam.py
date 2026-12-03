"""
Phase 4 — Real-time road damage detection from a webcam, a phone camera
stream, or a video file played as if it were live.

Usage (from the project root)
-----
    python -m src.realtime.webcam                         # default camera (index 0)
    python -m src.realtime.webcam --source 1              # another camera
    python -m src.realtime.webcam --source http://192.168.1.23:8080/video
                                  # phone running an "IP Webcam"-type app on the same Wi-Fi
    python -m src.realtime.webcam --record                # also save the annotated stream (MP4)

Keys (click the video window first):  q or Esc = quit · s = snapshot · p = pause

Snapshots and recordings go to media/results/live/<session>/.
macOS asks once for camera permission for the app running Python (Terminal or
VS Code): allow it in System Settings → Privacy & Security → Camera.

GPS is not available from a laptop webcam. Location-tagged live detection
comes in Phase 5 (phone browser GPS / USB GPS receiver).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from src.config import CLASS_CODES, CLASS_NAMES, MEDIA_RESULTS_DIR
from src.inference.counting import UniqueCounter
from src.inference.detector import Detector, add_detector_args, detector_from_args
from src.inference.drawing import draw_hud
from src.inference.video_io import open_source, open_writer, source_fps

WINDOW = "Road damage detection  (q = quit, s = snapshot, p = pause)"


def run(det: Detector, source, out_dir: Path, display: bool = True, record: bool = False,
        max_frames: int | None = None, min_hits: int = 3) -> dict:
    cap = open_source(source)
    counter = UniqueCounter(min_hits=min_hits)
    det.reset_tracker()
    writer, fps_ema, n, snaps, paused = None, 0.0, 0, 0, False
    t_prev = time.perf_counter()
    frame = annotated = None
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            dets = det.track(frame)
            counter.update(dets, n)
            t_now = time.perf_counter()
            fps = 1 / max(t_now - t_prev, 1e-6)
            t_prev = t_now
            fps_ema = fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * fps
            uniq, now = counter.counts(), Detector.counts(dets)
            lines = [f"LIVE  {fps_ema:4.1f} FPS   device: {det.device}"] + [
                f"{c} {CLASS_NAMES[c].replace('_', ' ')}: {now[c]} now, {uniq[c]} total" for c in CLASS_CODES]
            annotated = draw_hud(det.annotate(frame, dets), lines, [None] + CLASS_CODES)
            if record:
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer, _ = open_writer(out_dir / "live_recording.mp4", source_fps(cap, 15.0), (w, h))
                writer.write(annotated)
            n += 1
        if display:
            cv2.imshow(WINDOW, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                paused = not paused
            if key == ord("s") and annotated is not None:
                snaps += 1
                cv2.imwrite(str(out_dir / f"snapshot_{snaps:03d}.jpg"), annotated)
                (out_dir / f"snapshot_{snaps:03d}.json").write_text(json.dumps(
                    {"time": datetime.now().isoformat(timespec="seconds"),
                     "detections": [d.to_dict() for d in dets]}, indent=2))
                print(f"snapshot {snaps} saved")
        if max_frames and n >= max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()
    if display:
        cv2.destroyAllWindows()
    summary = {"source": str(source), "frames": n, "mean_fps": round(fps_ema, 2),
               "unique_damage_counts": counter.counts(), "snapshots": snaps,
               "recording": str(out_dir / "live_recording.mp4") if record else None}
    (out_dir / "session_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-time road damage detection")
    ap.add_argument("--source", default="0", help="camera index, video file or stream URL")
    ap.add_argument("--record", action="store_true", help="save the annotated stream as MP4")
    ap.add_argument("--no-display", action="store_true", help="run without a window (testing)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--min-hits", type=int, default=3)
    add_detector_args(ap)
    args = ap.parse_args()

    det = detector_from_args(args)
    out_dir = MEDIA_RESULTS_DIR / "live" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    s = run(det, args.source, out_dir, display=not args.no_display, record=args.record,
            max_frames=args.max_frames, min_hits=args.min_hits)
    print(json.dumps(s, indent=2))
    print(f"Session files in {out_dir}")


if __name__ == "__main__":
    main()
