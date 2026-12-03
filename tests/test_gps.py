"""Tests for GPS tracks (GPX / NMEA), video start time, distance/merging, DB migration and video geotagging.

All coordinates here are made-up test values; they are never written to the real database.
"""
from __future__ import annotations

import json
import sqlite3
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.gps.geo import haversine_m, merge_nearby
from src.gps.track import load_track, parse_gpx, parse_nmea
from src.gps.video_time import mp4_creation_time

T0 = datetime(2026, 1, 15, 9, 0, 0, tzinfo=timezone.utc)


def gpx_text(points) -> str:
    pts = "\n".join(f'<trkpt lat="{lat}" lon="{lon}"><ele>5</ele><time>{t.strftime("%Y-%m-%dT%H:%M:%SZ")}</time></trkpt>'
                    for t, lat, lon in points)
    return ('<?xml version="1.0"?><gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">'
            f"<trk><trkseg>{pts}</trkseg></trk></gpx>")


# ------------------------------------------------------------------ tracks
def test_gpx_interpolation_and_limits():
    tr = parse_gpx(gpx_text([(T0, 10.0, 20.0), (T0 + timedelta(seconds=10), 10.001, 20.002)]))
    assert len(tr) == 2
    assert tr.position_at(T0 + timedelta(seconds=5)) == pytest.approx((10.0005, 20.001))
    assert tr.position_at(T0 - timedelta(seconds=60)) is None          # before the track
    assert tr.position_at(T0 + timedelta(seconds=600)) is None         # after the track


def test_gap_in_track_gives_no_position():
    tr = parse_gpx(gpx_text([(T0, 10.0, 20.0), (T0 + timedelta(seconds=120), 10.01, 20.01)]))
    assert tr.position_at(T0 + timedelta(seconds=60)) is None          # 120 s gap > 30 s limit


def test_naive_time_is_local_time():
    tr = parse_gpx(gpx_text([(T0, 10.0, 20.0), (T0 + timedelta(seconds=10), 10.0, 20.001)]))
    local_naive = (T0 + timedelta(seconds=5)).astimezone().replace(tzinfo=None)
    assert tr.position_at(local_naive) is not None


def _nmea(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


def test_nmea_rmc_parsing_and_checksum():
    good = _nmea("GPRMC,090000.00,A,1000.000,N,02000.000,E,10.0,90.0,150126,,,A")
    later = _nmea("GNRMC,090010.00,A,1000.060,N,02000.120,E,10.0,90.0,150126,,,A")
    nofix = _nmea("GPRMC,090005.00,V,1000.030,N,02000.060,E,,,150126,,,N")
    corrupt = good[:-2] + "00"
    tr = parse_nmea("\n".join([good, nofix, corrupt, "garbage line", later]))
    assert len(tr) == 2                                                   # 'V' and bad checksum skipped
    assert tr.start == T0
    lat, lon = tr.position_at(T0 + timedelta(seconds=5))
    assert lat == pytest.approx(10.0005) and lon == pytest.approx(20.001)


def test_load_track_by_extension(tmp_path):
    p = tmp_path / "a.gpx"
    p.write_text(gpx_text([(T0, 1.0, 2.0)]))
    assert len(load_track(p)) == 1
    with pytest.raises(ValueError):
        load_track(tmp_path / "a.kml")


# -------------------------------------------------------- video start time
def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def test_mp4_creation_time(tmp_path):
    secs = int((T0 - datetime(1904, 1, 1, tzinfo=timezone.utc)).total_seconds())
    mvhd = bytes([0, 0, 0, 0]) + struct.pack(">II", secs, secs) + bytes(88)
    data = _box(b"ftyp", b"isom" + bytes(4)) + _box(b"moov", _box(b"mvhd", mvhd))
    p = tmp_path / "v.mp4"
    p.write_bytes(data)
    assert mp4_creation_time(p) == T0
    zero = _box(b"ftyp", b"isom" + bytes(4)) + _box(b"moov", _box(b"mvhd", bytes(100)))
    p.write_bytes(zero)
    assert mp4_creation_time(p) is None                                  # clock never set


# --------------------------------------------------------- distance, merge
def test_haversine():
    assert haversine_m(0, 0, 1, 0) == pytest.approx(111_195, rel=1e-3)   # one degree of latitude
    assert haversine_m(10, 20, 10, 20) == 0


def test_merge_nearby_same_class_only():
    d = lambda c, lat, lon, conf: SimpleNamespace(class_code=c, lat=lat, lon=lon, confidence=conf)
    near = 0.00003                                                        # about 3.3 m of latitude
    items = [d("D40", 10.0, 20.0, 0.9), d("D40", 10.0 + near, 20.0, 0.5),   # same pothole twice
             d("D00", 10.0, 20.0, 0.7),                                     # crack at the same spot
             d("D40", 10.01, 20.0, 0.8),                                    # pothole 1.1 km away
             d("D40", None, None, 0.99)]                                    # no GPS: ignored
    sites = merge_nearby(items, radius_m=10)
    assert sorted((s.class_code, len(s.members)) for s in sites) == [("D00", 1), ("D40", 1), ("D40", 2)]
    assert all(s.members[0].confidence >= m.confidence for s in sites for m in s.members)


# ------------------------------------------------------------- migration
def test_migrates_version0_database(tmp_path):
    from src.database import crud
    from src.database.session import SCHEMA_VERSION, make_engine, make_session_factory
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE captures (id INTEGER NOT NULL PRIMARY KEY, kind VARCHAR(10) NOT NULL, original_name VARCHAR(255),
            media_path VARCHAR(500), result_path VARCHAR(500), status VARCHAR(12) NOT NULL, progress FLOAT NOT NULL,
            error TEXT, model_name VARCHAR(255), conf_threshold FLOAT, width INTEGER, height INTEGER,
            frames_processed INTEGER, duration_s FLOAT, captured_at DATETIME, created_at DATETIME NOT NULL,
            lat FLOAT, lon FLOAT, gps_source VARCHAR(10), gps_accuracy_m FLOAT, summary_json TEXT,
            CHECK (gps_source IS NULL OR gps_source IN ('exif', 'manual', 'browser')));
        CREATE TABLE detections (id INTEGER NOT NULL PRIMARY KEY,
            capture_id INTEGER NOT NULL REFERENCES captures (id) ON DELETE CASCADE, class_code VARCHAR(3) NOT NULL,
            confidence FLOAT NOT NULL, x1 FLOAT, y1 FLOAT, x2 FLOAT, y2 FLOAT, frame_idx INTEGER, time_s FLOAT,
            track_id INTEGER, frames_seen INTEGER, lat FLOAT, lon FLOAT, gps_source VARCHAR(10), gps_accuracy_m FLOAT,
            detected_at DATETIME NOT NULL,
            CHECK (gps_source IS NULL OR gps_source IN ('exif', 'manual', 'browser')));
        INSERT INTO captures VALUES (1, 'video', 'old.mp4', NULL, NULL, 'done', 1.0, NULL, NULL, 0.25, NULL, NULL,
            NULL, NULL, NULL, '2026-12-01 10:00:00', NULL, NULL, NULL, NULL, NULL);
        INSERT INTO detections (id, capture_id, class_code, confidence, detected_at) VALUES
            (1, 1, 'D40', 0.8, '2026-12-01 10:00:01');
    """)
    con.close()
    SL = make_session_factory(make_engine(path))
    assert (tmp_path / "old.db.bak-v0").exists()
    with SL() as db:
        assert crud.stats(db)["detections"] == 1                         # data kept
        d = crud.get_capture(db, 1).detections[0]
        d.lat, d.lon, d.gps_source = 1.0, 2.0, "gpx"                      # newly allowed value
        db.commit()
        crud.delete_capture(db, 1)
        assert crud.stats(db)["detections"] == 0                         # cascade still works
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


# ----------------------------------------------------------- video geotag
def test_geotag_video_places_instances_at_last_seen_time(tmp_path):
    from backend.engine import Engine, ModelInfo
    from src.database import crud
    from src.database.session import make_engine, make_session_factory

    media = tmp_path / "media"
    (media / "uploads" / "tracks").mkdir(parents=True)
    (media / "uploads" / "videos").mkdir(parents=True)
    (media / "uploads" / "videos" / "v.mp4").write_bytes(b"")             # no creation time inside
    track = media / "uploads" / "tracks" / "t.gpx"
    track.write_text(gpx_text([(T0 + timedelta(seconds=s), 10.0 + s * 1e-5, 20.0) for s in range(0, 31)]))
    SL = make_session_factory(make_engine(tmp_path / "g.db"))
    with SL() as db:
        cap = crud.create_capture(db, kind="video", media_path="uploads/videos/v.mp4", status="done",
                                  summary_json=json.dumps({"source_fps": 10.0}))
        crud.add_detections(db, cap.id, [dict(class_code="D40", confidence=0.9, track_id=7, frame_idx=0, time_s=0.0),
                                         dict(class_code="D00", confidence=0.6, track_id=8, frame_idx=50, time_s=5.0)])
        cid = cap.id
    out = media / "results" / "web" / "videos" / f"{cid:05d}"
    out.mkdir(parents=True)
    (out / "unique_damage.csv").write_text("track_id,class_code,frames_seen,first_frame,last_frame,best_confidence\n"
                                           "7,D40,40,0,100,0.9\n8,D00,600,50,650,0.6\n")
    eng = Engine(ModelInfo(Path("unused.pt"), "test", False), SL, media)

    g = eng.geotag_video(cid, "uploads/tracks/t.gpx", "t.gpx")          # no start time anywhere
    assert g["located"] == 0 and "recording time" in g["problem"]

    g = eng.geotag_video(cid, "uploads/tracks/t.gpx", "t.gpx", start_override=T0.isoformat(), offset_s=0)
    assert g["located"] == 1 and g["instances"] == 2                    # track 8 last seen at 65 s: off the track
    with SL() as db:
        d7, d8 = sorted(crud.get_capture(db, cid).detections, key=lambda d: d.track_id)
        assert d7.gps_source == "gpx" and d7.lat == pytest.approx(10.0 + 10 * 1e-5)   # last frame 100 = 10 s
        assert d8.lat is None and d8.gps_source is None
