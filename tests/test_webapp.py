"""Tests for the web application pieces: EXIF GPS, database CRUD, reports and the HTTP routes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.gps.exif import dms_to_decimal, read_exif_location, valid_lat_lon

# A made-up coordinate used only inside these tests (never written to the real database).
TEST_LAT, TEST_LON = 10.5, -20.25


# ------------------------------------------------------------------ EXIF GPS
def _jpeg_with_gps(path: Path, lat: float, lon: float) -> None:
    def dms(v):
        v = abs(v)
        d = int(v)
        m = int((v - d) * 60)
        s = round(((v - d) * 60 - m) * 60, 4)
        return (float(d), float(m), float(s))
    exif = Image.Exif()
    exif[0x8825] = {1: "N" if lat >= 0 else "S", 2: dms(lat), 3: "E" if lon >= 0 else "W", 4: dms(lon)}
    Image.new("RGB", (64, 48), (90, 90, 90)).save(path, exif=exif)


def test_dms_to_decimal():
    assert dms_to_decimal((23, 46, 50.88), "N") == pytest.approx(23.7808, abs=1e-6)
    assert dms_to_decimal((20, 15, 0), "W") == pytest.approx(-20.25)


def test_read_exif_location_roundtrip(tmp_path):
    p = tmp_path / "gps.jpg"
    _jpeg_with_gps(p, TEST_LAT, TEST_LON)
    loc = read_exif_location(p)
    assert loc is not None
    assert loc.lat == pytest.approx(TEST_LAT, abs=1e-5)
    assert loc.lon == pytest.approx(TEST_LON, abs=1e-5)


def test_photo_without_gps_has_no_location(tmp_path):
    p = tmp_path / "plain.jpg"
    Image.new("RGB", (32, 32)).save(p)
    assert read_exif_location(p) is None


def test_valid_lat_lon():
    assert valid_lat_lon("10.5", "-20.25") == (10.5, -20.25)
    assert valid_lat_lon("91", "0") is None
    assert valid_lat_lon("abc", "1") is None
    assert valid_lat_lon("0", "0") is None          # "no fix" placeholder written by some apps


# ------------------------------------------------------------------ database
@pytest.fixture
def db(tmp_path):
    from src.database.session import make_engine, make_session_factory
    SessionLocal = make_session_factory(make_engine(tmp_path / "t.db"))
    with SessionLocal() as s:
        yield s


def test_crud_filters_stats_and_cascade(db):
    from src.database import crud
    from src.database.crud import DetectionFilter
    from src.database.models import Detection

    located = crud.create_capture(db, kind="image", original_name="a.jpg", lat=TEST_LAT, lon=TEST_LON, gps_source="exif")
    plain = crud.create_capture(db, kind="video", original_name="b.mp4")
    crud.add_detections(db, located.id, [
        dict(class_code="D40", confidence=0.9, lat=TEST_LAT, lon=TEST_LON, gps_source="exif"),
        dict(class_code="D00", confidence=0.3, lat=TEST_LAT, lon=TEST_LON, gps_source="exif")])
    crud.add_detections(db, plain.id, [dict(class_code="D10", confidence=0.6, track_id=4, frames_seen=9)])

    assert len(crud.query_detections(db, DetectionFilter())) == 3
    assert [d.class_code for d in crud.query_detections(db, DetectionFilter(classes=["D40"]))] == ["D40"]
    assert len(crud.query_detections(db, DetectionFilter(min_conf=0.5))) == 2
    assert len(crud.query_detections(db, DetectionFilter(located_only=True))) == 2
    assert len(crud.query_detections(db, DetectionFilter(kind="video"))) == 1
    assert crud.query_detections(db, DetectionFilter(classes=[])) == []

    s = crud.stats(db)
    assert s["captures"] == 2 and s["detections"] == 3 and s["located"] == 2
    assert s["detections_by_class"] == {"D00": 1, "D10": 0 + 1, "D20": 0, "D40": 1}

    crud.delete_capture(db, located.id)                  # ON DELETE CASCADE removes its detections
    assert db.query(Detection).count() == 1


def test_database_rejects_half_a_location(db):
    from sqlalchemy.exc import IntegrityError
    from src.database import crud
    with pytest.raises(IntegrityError):
        crud.create_capture(db, kind="image", lat=TEST_LAT)          # latitude without longitude
    db.rollback()
    with pytest.raises(IntegrityError):
        crud.create_capture(db, kind="drone")                         # unknown capture kind


def test_filter_from_query_params():
    from src.database.crud import DetectionFilter
    f = DetectionFilter.from_params(classes="D00,D99", min_conf="2", kind="satellite", date_from="nope")
    assert f.classes == ["D00"] and f.min_conf == 1.0 and f.kind is None and f.date_from is None
    assert DetectionFilter.from_params().classes == ["D00", "D10", "D20", "D40"]


def test_reports_csv_and_pdf(db):
    from src.database import crud
    from src.database.crud import DetectionFilter
    from src.reports.export import detections_csv, detections_pdf
    cap = crud.create_capture(db, kind="image", original_name="a.jpg")
    crud.add_detections(db, cap.id, [dict(class_code="D20", confidence=0.77, x1=1, y1=2, x2=30, y2=40)])
    rows = crud.query_detections(db, DetectionFilter())
    text = detections_csv(rows)
    assert text.splitlines()[0].startswith("detection_id,capture_id,source")
    assert ",D20,alligator_crack,0.77," in text
    assert detections_pdf(rows, filter_text="all").startswith(b"%PDF")


# ------------------------------------------------------------------ HTTP routes
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient
    from backend.app import create_app
    from backend.engine import find_weights
    try:
        find_weights()
    except FileNotFoundError:
        pytest.skip("no model weights available")
    tmp = tmp_path_factory.mktemp("app")
    app = create_app(db_path=tmp / "app.db", media_dir=tmp / "media", start_worker=False)
    with TestClient(app) as c:
        yield c


def test_pages_render(client):
    for path in ("/", "/image", "/video", "/live", "/map", "/reports", "/api/health", "/api/stats"):
        assert client.get(path).status_code == 200, path
    assert client.get("/captures/12345").status_code == 404


def test_photo_upload_stores_exif_location(client, tmp_path):
    p = tmp_path / "road.jpg"
    _jpeg_with_gps(p, TEST_LAT, TEST_LON)
    with open(p, "rb") as f:
        r = client.post("/image", files={"files": ("road.jpg", f, "image/jpeg")}, data={"conf": "0.25"})
    assert r.status_code == 200
    assert "photo GPS" in r.text
    caps = client.get("/api/stats").json()
    assert caps["captures_by_kind"]["image"] == 1


def test_rejects_wrong_file_types(client):
    r = client.post("/image", files={"files": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400 and "not a JPEG or PNG" in r.text
    r = client.post("/video", files={"file": ("clip.txt", b"x", "text/plain")})
    assert r.status_code == 400


def test_live_session_api(client):
    import cv2
    cid = client.post("/api/live/start", data={"conf": "0.25"}).json()["capture_id"]
    jpg = cv2.imencode(".jpg", np.full((240, 320, 3), 120, np.uint8))[1].tobytes()
    r = client.post("/api/live/frame", data={"capture_id": cid, "lat": str(TEST_LAT), "lon": str(TEST_LON)},
                    files={"frame": ("f.jpg", jpg, "image/jpeg")})
    assert r.status_code == 200 and set(r.json()["counts"]) == {"D00", "D10", "D20", "D40"}
    assert client.post("/api/live/stop", data={"capture_id": cid}).status_code == 200
    # frames for a finished session are refused
    r = client.post("/api/live/frame", data={"capture_id": cid}, files={"frame": ("f.jpg", jpg, "image/jpeg")})
    assert r.status_code == 409


def test_geojson_and_report_downloads(client):
    g = client.get("/api/detections.geojson").json()
    assert g["type"] == "FeatureCollection" and g["located"] <= g["matched"]
    r = client.get("/reports/detections.csv?filtered=1&classes=D40")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    r = client.get("/reports/report.pdf")
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
