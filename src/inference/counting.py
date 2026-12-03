"""
Counting unique damage instances in a video.

Why not just add up the detections in every frame? A pothole stays in view for
many frames, so adding them up counts the same pothole 20+ times. The tracker
gives each physical object a track_id that persists across frames. We count each
track once, with two safeguards:

* min_hits: a track must be seen in at least this many frames before it counts,
  which filters out one-frame flickers (false alarms)
* majority vote: the class of a track is the class it was given most often, so a
  crack that flickers between D00 and D10 is still counted once
"""
from __future__ import annotations

from collections import Counter, defaultdict

from src.config import CLASS_CODES


class UniqueCounter:
    def __init__(self, min_hits: int = 3):
        self.min_hits = min_hits
        self._votes: dict[int, Counter] = defaultdict(Counter)
        self._best_conf: dict[int, float] = {}
        self._first_frame: dict[int, int] = {}
        self._last_frame: dict[int, int] = {}

    def update(self, detections, frame_idx: int) -> list[int]:
        """Add one frame of tracked detections. Returns track ids that became 'confirmed' now."""
        newly = []
        for d in detections:
            if d.track_id is None:
                continue
            before = sum(self._votes[d.track_id].values())
            self._votes[d.track_id][d.class_code] += 1
            self._best_conf[d.track_id] = max(self._best_conf.get(d.track_id, 0.0), d.confidence)
            self._first_frame.setdefault(d.track_id, frame_idx)
            self._last_frame[d.track_id] = frame_idx
            if before + 1 == self.min_hits:
                newly.append(d.track_id)
        return newly

    def confirmed(self) -> dict[int, str]:
        """{track_id: class_code} for tracks seen in >= min_hits frames."""
        return {tid: v.most_common(1)[0][0] for tid, v in self._votes.items()
                if sum(v.values()) >= self.min_hits}

    def counts(self) -> dict[str, int]:
        out = {c: 0 for c in CLASS_CODES}
        for code in self.confirmed().values():
            out[code] = out.get(code, 0) + 1
        return out

    def track_table(self) -> list[dict]:
        rows = []
        for tid, code in sorted(self.confirmed().items()):
            rows.append({"track_id": tid, "class_code": code, "frames_seen": sum(self._votes[tid].values()),
                         "first_frame": self._first_frame[tid], "last_frame": self._last_frame[tid],
                         "best_confidence": round(self._best_conf[tid], 4)})
        return rows
