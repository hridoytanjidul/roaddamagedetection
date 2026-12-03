"""
Model loading and all detection work done by the web application.

* One lock guards the GPU, so a video being processed in the background and a
  live-camera frame never run on the model at the same time (PyTorch on Apple's
  MPS backend is not safe for parallel inference). Video frames take the lock one
  frame at a time, so live mode keeps working (more slowly) while a video runs.
* Three separate model instances are used: photos (plain prediction), live camera
  (tracking state for one session) and the video worker (tracking state for one
  video). Separate instances keep the trackers from mixing up objects.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src.config import DEFAULT_CONF, DEFAULT_WEIGHTS, MODELS_DIR, PROJECT_ROOT
from src.database import crud
from src.database.models import Detection
from src.inference.counting import UniqueCounter
from src.inference.detector import Detector

log = logging.getLogger("rdd.engine")

STAND_IN_WEIGHTS = MODELS_DIR / "stand_in" / "yolo26s_1epoch_speedtest.pt"


@dataclass
class ModelInfo:
    path: Path
    label: str              # shown in the UI
    is_stand_in: bool
    note: str = ""


def find_weights(explicit: str | Path | None = None) -> ModelInfo:
    """Pick the model: --weights / RDD_WEIGHTS, then the trained YOLO26s, then YOLO11s,
    then the 1-epoch stand-in used for development."""
    explicit = explicit or os.environ.get("RDD_WEIGHTS")
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Model weights not found: {p}")
        return ModelInfo(p, _label(p), is_stand_in=(p.resolve() == STAND_IN_WEIGHTS.resolve()))
    for p in (DEFAULT_WEIGHTS, MODELS_DIR / "yolo11s_640" / "weights" / "best.pt"):
        if p.exists():
            return ModelInfo(p, _label(p), is_stand_in=False)
    if STAND_IN_WEIGHTS.exists():
        return ModelInfo(STAND_IN_WEIGHTS, "YOLO26s stand-in (1 training epoch)", is_stand_in=True,
                         note="This is the 1-epoch speed-test model (validation mAP@0.5 = 0.13), used "
                              "only to develop the app. Expect missed and wrong detections until the "
                              "trained model from Kaggle is placed at models/yolo26s_640/weights/best.pt.")
    raise FileNotFoundError("No model weights found. Put a trained best.pt at "
                            f"{DEFAULT_WEIGHTS.relative_to(PROJECT_ROOT)} or pass --weights.")


def _label(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


class _LockedDetector:
    """Wraps a Detector so every model call holds the shared GPU lock."""

    def __init__(self, det: Detector, lock: threading.Lock):
        self._det, self._lock = det, lock

    def __getattr__(self, name):
        return getattr(self._det, name)

    def predict(self, frame):
        with self._lock:
            return self._det.predict(frame)

    def track(self, frame):
        with self._lock:
            return self._det.track(frame)


@dataclass
class LiveSession:
    capture_id: int
    started: float
    counter: UniqueCounter
    frame_idx: int = 0
    last_frame_at: float = 0.0
    stored: dict = None          # track_id -> detection row id

    def __post_init__(self):
        self.stored = {}


class Engine:
    def __init__(self, model: ModelInfo, session_factory, media_dir: Path):
        self.model = model
        self.SessionLocal = session_factory
        self.media_dir = media_dir
        self.lock = threading.Lock()
        self._dets: dict[str, Detector] = {}
        self._make_lock = threading.Lock()
        self.jobs: queue.Queue[int | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self.live: LiveSession | None = None
        self.live_lock = threading.Lock()

    # ------------------------------------------------------------ detectors
    def detector(self, role: str) -> Detector:
        with self._make_lock:
            if role not in self._dets:
                log.info("loading %s model for %s", self.model.label, role)
                self._dets[role] = Detector(self.model.path, conf=DEFAULT_CONF)
            return self._dets[role]

    def detect_image(self, image_bgr: np.ndarray, conf: float):
        det = self.detector("image")
        with self.lock:
            det.conf = conf
            return det.predict(image_bgr)

    # ---------------------------------------------------------- video jobs
    def start(self) -> None:
        if self._worker is None:
            self._worker = threading.Thread(target=self._video_worker, name="video-worker", daemon=True)
            self._worker.start()
        # re-queue videos that were waiting or running when the server last stopped
        with self.SessionLocal() as db:
            for cap in crud.list_captures(db, kind="video", limit=1000):
                if cap.status in ("queued", "processing"):
                    crud.update_capture(db, cap.id, status="queued", progress=0.0)
                    self.jobs.put(cap.id)

    def stop(self) -> None:
        self.stop_live()
        self.jobs.put(None)

    def enqueue_video(self, capture_id: int) -> None:
        self.jobs.put(capture_id)

    def _video_worker(self) -> None:
        while True:
            cid = self.jobs.get()
            if cid is None:
                return
            try:
                self._process_video(cid)
            except Exception as e:      # keep the worker alive; record the error on the capture
                log.exception("video %s failed", cid)
                with self.SessionLocal() as db:
                    crud.update_capture(db, cid, status="failed", error=f"{type(e).__name__}: {e}")

    def _process_video(self, cid: int) -> None:
        from src.inference.video import process_video

        with self.SessionLocal() as db:
            cap = crud.get_capture(db, cid)
            if cap is None or cap.status == "done":
                return
            src_path = self.media_dir / cap.media_path
            summary = json.loads(cap.summary_json or "{}")
            stride = int(summary.get("requested_stride", 1))
            conf = cap.conf_threshold or DEFAULT_CONF
            crud.update_capture(db, cid, status="processing", progress=0.0, error=None)
            # a re-run replaces earlier partial results
            for d in list(cap.detections):
                db.delete(d)
            db.commit()

        out_rel = Path("results") / "web" / "videos" / f"{cid:05d}"
        out_dir = self.media_dir / out_rel
        out_dir.mkdir(parents=True, exist_ok=True)
        det = self.detector("video")
        det.conf = conf
        last = [0.0]

        def progress(done: int, total: int) -> None:
            now = time.monotonic()
            if total and now - last[0] > 1.0:
                last[0] = now
                with self.SessionLocal() as db:
                    crud.update_capture(db, cid, progress=min(done / total, 0.99))

        s = process_video(_LockedDetector(det, self.lock), str(src_path), out_dir, stride=stride,
                          track=True, min_hits=3, progress=progress)
        fps = s.get("source_fps") or 30.0
        rows = []
        uniq = out_dir / "unique_damage.csv"
        if uniq.exists():
            with open(uniq) as f:
                for r in csv.DictReader(f):
                    first = int(r["first_frame"])
                    rows.append({"class_code": r["class_code"], "confidence": float(r["best_confidence"]),
                                 "track_id": int(r["track_id"]), "frames_seen": int(r["frames_seen"]),
                                 "frame_idx": first, "time_s": round(first / fps, 2)})
        video_name = Path(s["output_video"]).name
        for k in ("requested_stride", "track_path", "track_name", "start_override", "offset_s"):
            if k in summary:
                s[k] = summary[k]
        with self.SessionLocal() as db:
            crud.add_detections(db, cid, rows)
            crud.update_capture(db, cid, status="done", progress=1.0,
                                result_path=str(out_rel / video_name), summary_json=json.dumps(s),
                                width=s["resolution"][0], height=s["resolution"][1],
                                frames_processed=s["frames_processed"],
                                duration_s=round(s["frames_read"] / fps, 2))
        if s.get("track_path"):
            self.geotag_video(cid, s["track_path"], s.get("track_name"), s.get("start_override"),
                              float(s.get("offset_s") or 0))

    # ------------------------------------------------- video + GPS track
    def geotag_video(self, cid: int, track_rel: str, track_name: str | None = None,
                     start_override: str | None = None, offset_s: float = 0.0) -> dict:
        """Give each counted damage instance of a processed video the GPS-track position
        of the camera at the moment the instance was LAST seen. That is when the camera
        was closest to it (just before driving past), so it is the best available estimate.

        Instances whose moment falls outside the track, or inside a GPS gap, keep no location.
        """
        from src.gps.track import load_track
        from src.gps.video_time import mp4_creation_time

        track = load_track(self.media_dir / track_rel)
        with self.SessionLocal() as db:
            cap = crud.get_capture(db, cid)
            s = json.loads(cap.summary_json or "{}")
            fps = s.get("source_fps") or 30.0
            if start_override:
                start, start_source = datetime.fromisoformat(start_override), "typed in"
            else:
                start, start_source = mp4_creation_time(self.media_dir / cap.media_path), "video file"
            last_frame = {}
            uniq = self.media_dir / "results" / "web" / "videos" / f"{cid:05d}" / "unique_damage.csv"
            if uniq.exists():
                with open(uniq) as f:
                    last_frame = {int(r["track_id"]): int(r.get("last_frame") or r["first_frame"])
                                  for r in csv.DictReader(f)}
            located = 0
            for d in cap.detections:
                pos = None
                if start is not None:
                    frame = last_frame.get(d.track_id, d.frame_idx or 0)
                    pos = track.position_at(start + timedelta(seconds=offset_s + frame / fps))
                d.lat, d.lon = pos if pos else (None, None)
                d.gps_source = "gpx" if pos else None
                d.gps_accuracy_m = None
                located += pos is not None
            g = {"track_path": track_rel, "track_name": track_name, "track_points": len(track),
                 "track_start": track.start.isoformat() if track.start else None,
                 "track_end": track.end.isoformat() if track.end else None,
                 "video_start": start.isoformat() if start else None, "start_source": start_source,
                 # the same moments in this computer's local time, for display
                 "track_start_local": track.start.astimezone().strftime("%Y-%m-%d %H:%M:%S") if track.start else None,
                 "track_end_local": track.end.astimezone().strftime("%H:%M:%S") if track.end else None,
                 "video_start_local": start.astimezone().strftime("%Y-%m-%d %H:%M:%S") if start else None,
                 "offset_s": offset_s, "located": located, "instances": len(cap.detections)}
            if start is None:
                g["problem"] = ("The video file has no recording time. Type the time the video started "
                                "and try again.")
            elif len(track) == 0:
                g["problem"] = "The GPS file contains no usable track points."
            elif located == 0 and cap.detections:
                g["problem"] = ("None of the video's moments falls inside the GPS track. Check the start "
                                "time, the time zone and the clock offset.")
            s["geotag"] = g
            s.update({"track_path": track_rel, "track_name": track_name,
                      "start_override": start_override, "offset_s": offset_s})
            cap.summary_json = json.dumps(s)
            db.commit()
        return g

    # ----------------------------------------------------------- live mode
    def start_live(self, conf: float) -> int:
        with self.live_lock:
            self._finish_live_locked()
            with self.SessionLocal() as db:
                cap = crud.create_capture(db, kind="live", original_name="Live camera", status="processing",
                                          model_name=self.model.label, conf_threshold=conf,
                                          captured_at=datetime.now())
            det = self.detector("live")
            with self.lock:
                det.conf = conf
                det.reset_tracker()
            self.live = LiveSession(cap.id, time.monotonic(), UniqueCounter(min_hits=3),
                                    last_frame_at=time.monotonic())
            return cap.id

    def live_frame(self, capture_id: int, frame_bgr: np.ndarray, lat=None, lon=None, acc=None) -> dict:
        with self.live_lock:
            s = self.live
            if s is None or s.capture_id != capture_id:
                raise LookupError("This live session has ended. Start the camera again.")
            det = self.detector("live")
            with self.lock:
                dets = det.track(frame_bgr)
            s.frame_idx += 1
            s.last_frame_at = time.monotonic()
            newly = s.counter.update(dets, s.frame_idx)
            confirmed = s.counter.confirmed()
            new_rows = []
            if newly:
                t = round(time.monotonic() - s.started, 2)
                with self.SessionLocal() as db:
                    for d in dets:
                        if d.track_id in newly:
                            row = dict(class_code=confirmed[d.track_id], confidence=round(d.confidence, 4),
                                       x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2, frame_idx=s.frame_idx, time_s=t,
                                       track_id=d.track_id, frames_seen=s.counter.min_hits)
                            if lat is not None and lon is not None:
                                row.update(lat=lat, lon=lon, gps_source="browser", gps_accuracy_m=acc)
                            obj = Detection(capture_id=capture_id, **row)
                            db.add(obj)
                            db.flush()
                            s.stored[d.track_id] = obj.id
                            new_rows.append({"track_id": d.track_id, "class_code": row["class_code"],
                                             "confidence": row["confidence"], "located": lat is not None})
                    db.commit()
            return {
                "detections": [{**d.to_dict(), "confirmed": d.track_id in confirmed} for d in dets],
                "counts": s.counter.counts(),
                "new": new_rows,
                "frame": s.frame_idx,
                "width": int(frame_bgr.shape[1]), "height": int(frame_bgr.shape[0]),
            }

    def stop_live(self, capture_id: int | None = None) -> dict | None:
        with self.live_lock:
            if self.live is None or (capture_id is not None and self.live.capture_id != capture_id):
                return None
            return self._finish_live_locked()

    def _finish_live_locked(self) -> dict | None:
        s = self.live
        if s is None:
            return None
        self.live = None
        table = {r["track_id"]: r for r in s.counter.track_table()}
        with self.SessionLocal() as db:
            # final class = majority vote over the whole session, best confidence seen
            for tid, det_id in s.stored.items():
                r = table.get(tid)
                row = db.get(Detection, det_id)
                if r and row:
                    row.class_code, row.confidence, row.frames_seen = (r["class_code"], r["best_confidence"],
                                                                       r["frames_seen"])
            db.commit()
            summary = {"frames_processed": s.frame_idx, "unique_damage_counts": s.counter.counts(),
                       "min_hits": s.counter.min_hits}
            crud.update_capture(db, s.capture_id, status="done", progress=1.0, frames_processed=s.frame_idx,
                                duration_s=round(time.monotonic() - s.started, 1),
                                summary_json=json.dumps(summary))
        return summary
