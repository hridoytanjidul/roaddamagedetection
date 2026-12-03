"""
The web application (FastAPI). Start it with

    python -m backend                 # http://127.0.0.1:8000

Pages                                   JSON API (used by the pages' JavaScript)
  /            dashboard                  GET  /api/stats
  /image       detect damage in photos    GET  /api/captures/{id}        status of a video job
  /video       detect damage in a video   GET  /api/detections.geojson   map data (same filters as /reports)
  /live        live camera in the browser POST /api/live/start | frame | stop
  /map         map of located detections  GET  /api/health
  /reports     table + CSV / PDF export
  /captures/{id}  one photo / video / live session
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlencode

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from backend.engine import Engine, find_weights
from src.config import (CLASS_CODES, CLASS_COLORS_HEX, CLASS_NAMES, DEFAULT_CONF, IMAGE_EXTENSIONS, PROJECT_ROOT,
                        VIDEO_EXTENSIONS)
from src.database import crud
from src.database.crud import DetectionFilter
from src.database.session import make_engine, make_session_factory
from src.gps.exif import read_exif_datetime, read_exif_location, valid_lat_lon
from src.gps.geo import merge_nearby
from src.gps.track import TRACK_EXTENSIONS, load_track
from src.gps.video_time import mp4_creation_time
from src.inference.detector import Detector
from src.reports.export import detections_csv, detections_pdf

log = logging.getLogger("rdd.app")
FRONTEND = PROJECT_ROOT / "frontend"
DEFAULT_MEDIA = PROJECT_ROOT / "media"

CLASS_INFO = [{"code": c, "name": CLASS_NAMES[c].replace("_", " "), "color": CLASS_COLORS_HEX[c]} for c in CLASS_CODES]


def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name or "upload").stem).strip("._") or "upload"
    return stem[:60]


def _save_upload(upload: UploadFile, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    ext = Path(upload.filename or "").suffix.lower()
    dest = folder / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}_{_safe_stem(upload.filename)}{ext}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(upload.file, f, length=1024 * 1024)
    return dest


def _conf(value) -> float:
    try:
        return min(max(float(value), 0.01), 0.99)
    except (TypeError, ValueError):
        return DEFAULT_CONF


def _parse_start_time(value: str) -> str | None:
    """'2026-12-04T09:30:12' typed in this computer's local time -> ISO string with time zone."""
    value = (value or "").strip()
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).astimezone().isoformat()
    except ValueError:
        raise ValueError("The start time isn't a valid date and time.")


def _parse_offset(value: str) -> float:
    try:
        v = float(value) if str(value).strip() else 0.0
    except ValueError:
        raise ValueError("The clock offset must be a number of seconds, e.g. -3 or 12.5.")
    if abs(v) > 24 * 3600:
        raise ValueError("The clock offset must be within one day (±86400 s).")
    return v


def _save_track(upload: UploadFile, media: Path) -> tuple[str, str]:
    """Save and check an uploaded GPX / NMEA file. Returns (path relative to media, original name)."""
    name = upload.filename or "track"
    if Path(name).suffix.lower() not in TRACK_EXTENSIONS:
        raise ValueError(f"{name} is not a GPS track. Use a .gpx file or an NMEA log (.nmea, .txt, .log).")
    path = _save_upload(upload, media / "uploads" / "tracks")
    try:
        n = len(load_track(path))
    except Exception:
        n = 0
    if n == 0:
        path.unlink(missing_ok=True)
        raise ValueError(f"{name} contains no usable GPS points with times.")
    return str(path.relative_to(media)), name


def _filter_from_request(request: Request, located_only: bool = False) -> DetectionFilter:
    qp = request.query_params
    classes = ",".join(qp.getlist("classes")) if "classes" in qp else None
    if classes is None and qp.get("filtered"):         # form submitted with every class unticked
        classes = ""
    return DetectionFilter.from_params(classes=classes, min_conf=qp.get("min_conf"), kind=qp.get("kind"),
                                       date_from=qp.get("date_from"), date_to=qp.get("date_to"),
                                       located_only=located_only)


def create_app(db_path: str | Path | None = None, media_dir: str | Path | None = None,
               weights: str | Path | None = None, start_worker: bool = True) -> FastAPI:
    media = Path(media_dir or os.environ.get("RDD_MEDIA") or DEFAULT_MEDIA)
    (media / "uploads").mkdir(parents=True, exist_ok=True)
    (media / "results" / "web").mkdir(parents=True, exist_ok=True)
    SessionLocal = make_session_factory(make_engine(db_path))
    model = find_weights(weights)
    engine = Engine(model, SessionLocal, media)

    @asynccontextmanager
    async def lifespan(_app):
        if start_worker:
            engine.start()
        yield
        engine.stop()

    app = FastAPI(title="Road Damage Detection", lifespan=lifespan)
    app.state.engine = engine
    app.mount("/static", StaticFiles(directory=FRONTEND / "static"), name="static")
    app.mount("/media", StaticFiles(directory=media), name="media")
    templates = Jinja2Templates(directory=FRONTEND / "templates")
    templates.env.globals.update(classes=CLASS_INFO, class_names=CLASS_NAMES, class_colors=CLASS_COLORS_HEX,
                                 model=model, default_conf=DEFAULT_CONF)

    def media_url(rel: str | None) -> str | None:
        return f"/media/{rel}" if rel else None

    templates.env.globals["media_url"] = media_url

    def render(request: Request, name: str, status_code: int = 200, **ctx):
        return templates.TemplateResponse(request, name, {"page": name.split(".")[0], **ctx},
                                          status_code=status_code)

    # ================================================================ pages
    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request):
        with SessionLocal() as db:
            s = crud.stats(db)
            recent = crud.list_captures(db, limit=8)
        return render(request, "dashboard.html", stats=s, recent=recent)

    @app.get("/image", response_class=HTMLResponse)
    def image_page(request: Request):
        return render(request, "image.html", results=None, errors=[], conf=DEFAULT_CONF)

    @app.post("/image", response_class=HTMLResponse)
    def image_upload(request: Request, files: list[UploadFile] = File(...), conf: float = Form(DEFAULT_CONF),
                     lat: str = Form(""), lon: str = Form("")):
        conf = _conf(conf)
        manual = valid_lat_lon(lat, lon) if (lat.strip() or lon.strip()) else None
        errors, ids = [], []
        if (lat.strip() or lon.strip()) and manual is None:
            errors.append("The typed location was ignored: latitude must be −90…90 and longitude −180…180.")
        for up in files:
            if not up.filename or up.size == 0:       # the empty part a browser sends when nothing is chosen
                continue
            name = up.filename
            ext = Path(name).suffix.lower()
            if ext in (".heic", ".heif"):
                errors.append(f"{name}: HEIC photos can't be read. On an iPhone choose Settings → Camera → "
                              "Formats → Most Compatible, or export the photo as JPEG.")
                continue
            if ext not in IMAGE_EXTENSIONS:
                errors.append(f"{name}: not a JPEG or PNG photo.")
                continue
            path = _save_upload(up, media / "uploads" / "images")
            img = cv2.imread(str(path))                 # applies the EXIF rotation, like a photo viewer
            if img is None:
                path.unlink(missing_ok=True)
                errors.append(f"{name}: the file could not be opened as an image.")
                continue
            dets = engine.detect_image(img, conf)
            out_rel = Path("results") / "web" / "images" / f"{path.stem}_det.jpg"
            (media / out_rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(media / out_rel), Detector.annotate(img, dets), [cv2.IMWRITE_JPEG_QUALITY, 90])

            exif = read_exif_location(path)
            loc = {}
            if exif:
                loc = dict(lat=exif.lat, lon=exif.lon, gps_source="exif", gps_accuracy_m=exif.accuracy_m)
            elif manual:
                loc = dict(lat=manual[0], lon=manual[1], gps_source="manual", gps_accuracy_m=None)
            with SessionLocal() as db:
                cap = crud.create_capture(
                    db, kind="image", original_name=name, media_path=str(path.relative_to(media)),
                    result_path=str(out_rel), status="done", progress=1.0, model_name=model.label,
                    conf_threshold=conf, width=int(img.shape[1]), height=int(img.shape[0]),
                    captured_at=read_exif_datetime(path), **loc)
                crud.add_detections(db, cap.id, [
                    dict(class_code=d.class_code, confidence=round(d.confidence, 4),
                         x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2, **loc) for d in dets])
                ids.append(cap.id)
        with SessionLocal() as db:
            results = sorted(crud.list_captures(db, ids=ids, limit=len(ids) or 1), key=lambda c: c.id) if ids else []
        if not ids and not errors:
            errors.append("Choose at least one photo.")
        return render(request, "image.html", results=results, errors=errors, conf=conf,
                      status_code=200 if ids else 400)

    @app.get("/video", response_class=HTMLResponse)
    def video_page(request: Request):
        with SessionLocal() as db:
            recent = crud.list_captures(db, kind="video", limit=10)
        return render(request, "video.html", recent=recent, errors=[], conf=DEFAULT_CONF)

    @app.post("/video")
    def video_upload(request: Request, file: UploadFile = File(...), conf: float = Form(DEFAULT_CONF),
                     stride: int = Form(1), track: UploadFile | None = File(None), start_time: str = Form(""),
                     offset_s: str = Form("")):
        name = file.filename or ""
        errors = []
        if Path(name).suffix.lower() not in VIDEO_EXTENSIONS:
            errors.append(f"{name or 'That file'} is not a supported video ({', '.join(sorted(VIDEO_EXTENSIONS))}).")
        extra = {}
        try:
            extra["start_override"] = _parse_start_time(start_time)
            extra["offset_s"] = _parse_offset(offset_s)
            if track is not None and track.filename:
                extra["track_path"], extra["track_name"] = _save_track(track, media)
        except ValueError as e:
            errors.append(str(e))
        if errors:
            if extra.get("track_path"):
                (media / extra["track_path"]).unlink(missing_ok=True)
            with SessionLocal() as db:
                recent = crud.list_captures(db, kind="video", limit=10)
            return render(request, "video.html", status_code=400, recent=recent, conf=_conf(conf), errors=errors)
        path = _save_upload(file, media / "uploads" / "videos")
        stride = stride if stride in (1, 2, 3) else 1
        with SessionLocal() as db:
            cap = crud.create_capture(db, kind="video", original_name=name, media_path=str(path.relative_to(media)),
                                      status="queued", progress=0.0, model_name=model.label, conf_threshold=_conf(conf),
                                      summary_json=json.dumps({"requested_stride": stride, **extra}))
        engine.enqueue_video(cap.id)
        return RedirectResponse(f"/captures/{cap.id}", status_code=303)

    @app.post("/captures/{capture_id}/geotag", response_class=HTMLResponse)
    def capture_geotag(request: Request, capture_id: int, track: UploadFile | None = File(None),
                       start_time: str = Form(""), offset_s: str = Form("")):
        with SessionLocal() as db:
            cap = crud.get_capture(db, capture_id)
            if cap is None or cap.kind != "video" or cap.status != "done":
                raise HTTPException(409, "GPS tracks can be added to finished videos only.")
            summary = json.loads(cap.summary_json or "{}")
        try:
            start = _parse_start_time(start_time)
            offset = _parse_offset(offset_s)
            if track is not None and track.filename:
                track_rel, track_name = _save_track(track, media)
            elif summary.get("track_path"):
                track_rel, track_name = summary["track_path"], summary.get("track_name")
            else:
                raise ValueError("Choose a GPS track file (.gpx or NMEA).")
        except ValueError as e:
            return RedirectResponse(f"/captures/{capture_id}?geotag_error={quote(str(e))}#location", status_code=303)
        engine.geotag_video(capture_id, track_rel, track_name, start, offset)
        return RedirectResponse(f"/captures/{capture_id}#location", status_code=303)

    @app.get("/live", response_class=HTMLResponse)
    def live_page(request: Request):
        return render(request, "live.html", conf=DEFAULT_CONF)

    @app.get("/map", response_class=HTMLResponse)
    def map_page(request: Request):
        return render(request, "map.html")

    @app.get("/reports", response_class=HTMLResponse)
    def reports_page(request: Request):
        f = _filter_from_request(request)
        with SessionLocal() as db:
            rows = crud.query_detections(db, f)
        counts = {c: 0 for c in CLASS_CODES}
        for d in rows:
            counts[d.class_code] += 1
        qs = urlencode([(k, v) for k, v in request.query_params.multi_items()])
        return render(request, "reports.html", rows=rows[:500], total=len(rows), counts=counts, f=f,
                      located=sum(1 for d in rows if d.lat is not None), qs=qs)

    @app.get("/reports/detections.csv")
    def report_csv(request: Request):
        f = _filter_from_request(request)
        with SessionLocal() as db:
            text = detections_csv(crud.query_detections(db, f))
        fname = f"road_damage_{datetime.now():%Y%m%d_%H%M}.csv"
        return Response(text, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{fname}"'})

    @app.get("/reports/report.pdf")
    def report_pdf(request: Request):
        f = _filter_from_request(request)
        with SessionLocal() as db:
            pdf = detections_pdf(crud.query_detections(db, f), filter_text=f.as_text(), model_name=model.label)
        fname = f"road_damage_{datetime.now():%Y%m%d_%H%M}.pdf"
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{fname}"'})

    @app.get("/captures/{capture_id}", response_class=HTMLResponse)
    def capture_page(request: Request, capture_id: int):
        with SessionLocal() as db:
            cap = crud.get_capture(db, capture_id)
            if cap is None:
                return render(request, "not_found.html", status_code=404, what=f"Capture {capture_id}")
            dets = list(cap.detections)
        summary = json.loads(cap.summary_json) if cap.summary_json else {}
        files = []
        if cap.kind == "video" and cap.status == "done":
            folder = Path("results") / "web" / "videos" / f"{cap.id:05d}"
            for fn, label in (("detections.csv", "Every detection in every frame (CSV)"),
                              ("unique_damage.csv", "Each counted damage instance (CSV)"),
                              ("summary.json", "Processing summary (JSON)")):
                if (media / folder / fn).exists():
                    files.append((label, media_url(str(folder / fn))))
        file_start = None
        if cap.kind == "video" and cap.media_path:
            t = mp4_creation_time(media / cap.media_path)
            file_start = t.astimezone() if t else None
        return render(request, "capture.html", cap=cap, dets=dets, summary=summary, files=files,
                      file_start=file_start, geotag_error=request.query_params.get("geotag_error"))

    @app.post("/captures/{capture_id}/delete")
    def capture_delete(capture_id: int):
        with SessionLocal() as db:
            cap = crud.get_capture(db, capture_id)
            if cap is None:
                raise HTTPException(404, "No such capture")
            if cap.status in ("queued", "processing"):
                raise HTTPException(409, "Wait until processing has finished before deleting this capture.")
            kind = cap.kind
            paths = [cap.media_path, cap.result_path]
            crud.delete_capture(db, capture_id)
        for rel in filter(None, paths):
            p = (media / rel).resolve()
            if media.resolve() in p.parents and p.is_file():
                p.unlink()
        if kind == "video":
            shutil.rmtree(media / "results" / "web" / "videos" / f"{capture_id:05d}", ignore_errors=True)
        return RedirectResponse(f"/{kind}" if kind != "image" else "/reports", status_code=303)

    # ================================================================== API
    @app.get("/api/health")
    def health():
        return {"ok": True, "model": model.label, "stand_in": model.is_stand_in}

    @app.get("/api/stats")
    def api_stats():
        with SessionLocal() as db:
            return crud.stats(db)

    @app.get("/api/captures/{capture_id}")
    def api_capture(capture_id: int):
        with SessionLocal() as db:
            cap = crud.get_capture(db, capture_id)
            if cap is None:
                raise HTTPException(404, "No such capture")
            return {"id": cap.id, "kind": cap.kind, "status": cap.status, "progress": round(cap.progress or 0, 3),
                    "error": cap.error, "detections": len(cap.detections)}

    @app.get("/api/detections.geojson")
    def api_geojson(request: Request):
        """Located detections as GeoJSON. With ?merge_m=10, detections of the same class within
        10 m of each other are combined into one damage site (see src/gps/geo.py)."""
        f = _filter_from_request(request)
        try:
            merge_m = min(max(float(request.query_params.get("merge_m") or 0), 0.0), 100.0)
        except ValueError:
            merge_m = 0.0
        with SessionLocal() as db:
            rows = crud.query_detections(db, f)
        located = [d for d in rows if d.lat is not None]

        def props(d, count=1, ids=None, latest=None):
            return {"id": d.id, "capture_id": d.capture_id, "class_code": d.class_code,
                    "class_name": CLASS_NAMES[d.class_code].replace("_", " "),
                    "confidence": round(d.confidence, 3), "source": d.capture.kind,
                    "file": d.capture.original_name, "gps_source": d.gps_source,
                    "gps_accuracy_m": d.gps_accuracy_m, "count": count, "ids": ids or [d.id],
                    "detected_at": (latest or d.detected_at).isoformat(timespec="seconds")}

        if merge_m > 0:
            sites = merge_nearby(located, radius_m=merge_m)
            feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(st.lon, 7), round(st.lat, 7)]},
                      "properties": props(st.members[0], len(st.members), [m.id for m in st.members][:50],
                                          max(m.detected_at for m in st.members))}
                     for st in sites]
        else:
            feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [d.lon, d.lat]},
                      "properties": props(d)} for d in located]
        return JSONResponse({"type": "FeatureCollection", "features": feats, "matched": len(rows),
                             "located": len(located), "sites": len(feats), "merge_m": merge_m})

    @app.post("/api/live/start")
    def api_live_start(conf: float = Form(DEFAULT_CONF)):
        return {"capture_id": engine.start_live(_conf(conf))}

    @app.post("/api/live/frame")
    def api_live_frame(capture_id: int = Form(...), frame: UploadFile = File(...), lat: str = Form(""),
                       lon: str = Form(""), accuracy: str = Form("")):
        buf = np.frombuffer(frame.file.read(), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        if img is None:
            raise HTTPException(400, "The frame could not be decoded as an image.")
        loc = valid_lat_lon(lat, lon) if lat and lon else None
        try:
            acc = float(accuracy) if accuracy else None
        except ValueError:
            acc = None
        try:
            return engine.live_frame(capture_id, img, *(loc or (None, None)), acc)
        except LookupError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/live/stop")
    def api_live_stop(capture_id: int = Form(...)):
        return {"capture_id": capture_id, "summary": engine.stop_live(capture_id)}

    @app.exception_handler(404)
    async def not_found(request: Request, exc):
        if request.url.path.startswith(("/api/", "/media/", "/static/")):
            return JSONResponse({"detail": getattr(exc, "detail", "Not found")}, status_code=404)
        return render(request, "not_found.html", status_code=404, what="This page")

    return app
