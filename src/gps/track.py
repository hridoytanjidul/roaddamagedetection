"""
GPS tracks: read a GPX or NMEA log and look up where the device was at a given moment.

Why: a video file has no position per frame. If a phone (or the dashcam itself)
records a GPS track while the video is filmed, each video frame can be matched to
the track by time:

    position of a detection = track position at (video start time + seconds into the video)

Supported files
  .gpx              GPS Exchange Format, written by phone logger apps (e.g. "GPS Logger",
                    "Geo Tracker", Strava export) and many dashcams. Times are UTC.
  .nmea .txt .log   raw NMEA 0183 sentences from a GPS receiver or dashcam log. Only
                    $..RMC sentences are used: they carry date, time, a validity flag and
                    the position. Live reading from a USB/serial GPS receiver needs extra
                    hardware and the pyserial package; it is not implemented here.

    track = load_track("drive.gpx")
    track.position_at(datetime(2026, 12, 4, 9, 30, 12, tzinfo=timezone.utc))   # (lat, lon) or None
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from defusedxml import ElementTree as ET

NMEA_EXTENSIONS = {".nmea", ".txt", ".log"}
TRACK_EXTENSIONS = {".gpx"} | NMEA_EXTENSIONS


@dataclass(frozen=True)
class TrackPoint:
    time: datetime          # timezone-aware, UTC
    lat: float
    lon: float


class Track:
    def __init__(self, points: list[TrackPoint]):
        pts = sorted({p.time: p for p in points}.values(), key=lambda p: p.time)   # one point per timestamp
        self.points = pts
        self._t = [p.time.timestamp() for p in pts]

    def __len__(self) -> int:
        return len(self.points)

    @property
    def start(self) -> datetime | None:
        return self.points[0].time if self.points else None

    @property
    def end(self) -> datetime | None:
        return self.points[-1].time if self.points else None

    def position_at(self, t: datetime, max_gap_s: float = 30.0, tolerance_s: float = 5.0) -> tuple[float, float] | None:
        """Linear interpolation between the two track points around time t.

        Returns None when t lies outside the track (beyond `tolerance_s`) or inside a gap
        longer than `max_gap_s` (GPS signal lost), so no position is ever made up.
        """
        if not self.points:
            return None
        ts = _utc(t).timestamp()
        if ts < self._t[0] - tolerance_s or ts > self._t[-1] + tolerance_s:
            return None
        i = bisect.bisect_left(self._t, ts)
        if i == 0:
            return self.points[0].lat, self.points[0].lon
        if i >= len(self._t):
            return self.points[-1].lat, self.points[-1].lon
        a, b = self.points[i - 1], self.points[i]
        ta, tb = self._t[i - 1], self._t[i]
        if tb - ta > max_gap_s:
            return None
        f = (ts - ta) / (tb - ta) if tb > ta else 0.0
        return round(a.lat + f * (b.lat - a.lat), 7), round(a.lon + f * (b.lon - a.lon), 7)


def _utc(t: datetime) -> datetime:
    """Naive datetimes are taken as this computer's local time."""
    return t.astimezone(timezone.utc) if t.tzinfo else t.astimezone().astimezone(timezone.utc)


# ---------------------------------------------------------------------- GPX
def parse_gpx(data: bytes | str) -> Track:
    root = ET.fromstring(data.encode() if isinstance(data, str) else data)
    pts = []
    for el in root.iter():
        if not el.tag.endswith("trkpt"):
            continue
        t = next((c.text for c in el if c.tag.endswith("time") and c.text), None)
        try:
            lat, lon = float(el.get("lat")), float(el.get("lon"))
        except (TypeError, ValueError):
            continue
        if t is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        try:
            when = datetime.fromisoformat(t.strip().replace("Z", "+00:00"))
        except ValueError:
            continue
        pts.append(TrackPoint(_utc(when) if when.tzinfo else when.replace(tzinfo=timezone.utc), lat, lon))
    return Track(pts)


# --------------------------------------------------------------------- NMEA
def _nmea_checksum_ok(line: str) -> bool:
    if "*" not in line:
        return True                                    # some loggers omit the checksum
    body, _, cs = line[1:].partition("*")
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(cs[:2], 16)
    except ValueError:
        return False


def _nmea_coord(value: str, hemi: str, deg_digits: int) -> float:
    deg = float(value[:deg_digits])
    minutes = float(value[deg_digits:])
    v = deg + minutes / 60.0
    return -v if hemi in ("S", "W") else v


def parse_nmea(text: str) -> Track:
    """Read $GPRMC / $GNRMC / ... sentences. Sentences without a valid fix ('V') are skipped."""
    pts = []
    for raw in text.splitlines():
        line = raw.strip()
        start = line.find("$")
        if start < 0:
            continue
        line = line[start:]
        if len(line) < 7 or line[3:6] != "RMC" or not _nmea_checksum_ok(line):
            continue
        f = line.split("*")[0].split(",")
        try:
            hhmmss, status, lat, ns, lon, ew, ddmmyy = f[1], f[2], f[3], f[4], f[5], f[6], f[9]
        except IndexError:
            continue
        if status != "A" or not (hhmmss and lat and lon and ddmmyy):
            continue
        try:
            sec = float(hhmmss[4:])
            when = datetime(2000 + int(ddmmyy[4:6]), int(ddmmyy[2:4]), int(ddmmyy[0:2]),
                            int(hhmmss[0:2]), int(hhmmss[2:4]), int(sec), tzinfo=timezone.utc) \
                + timedelta(microseconds=round((sec % 1) * 1e6))
            pts.append(TrackPoint(when, _nmea_coord(lat, ns, 2), _nmea_coord(lon, ew, 3)))
        except ValueError:
            continue
    return Track(pts)


def load_track(path: str | Path) -> Track:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".gpx":
        return parse_gpx(path.read_bytes())
    if ext in NMEA_EXTENSIONS:
        return parse_nmea(path.read_text(errors="replace"))
    raise ValueError(f"Unsupported GPS track file {path.name}: use .gpx or an NMEA log (.nmea/.txt/.log)")
