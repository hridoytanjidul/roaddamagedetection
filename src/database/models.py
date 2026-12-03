"""
Database tables (SQLAlchemy 2 ORM, stored in SQLite).

Two tables are enough for the application:

  captures      one row per thing the user gave the system: an uploaded photo,
                an uploaded video, or one live-camera session
  detections    one row per damage instance found in a capture
                (photo: one per box · video and live: one per *tracked* instance,
                so a pothole seen in 40 frames is stored once)

        captures 1 ────< detections          (ON DELETE CASCADE)

Location columns (lat, lon, gps_source, gps_accuracy_m) hold the position of the
CAPTURING DEVICE (photo EXIF GPS, the browser's GPS in live mode, a GPS track matched
to a video by time ('gpx'), or coordinates the user typed in). They are NULL when no GPS was available; such rows are never drawn
on the map. Nothing in this project estimates a location from image pixels.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

KINDS = ("image", "video", "live")
STATUSES = ("queued", "processing", "done", "failed")
GPS_SOURCES = ("exif", "manual", "browser", "gpx")
CLASS_CODES = ("D00", "D10", "D20", "D40")


def _in(col: str, values) -> str:
    return f"{col} IN ({', '.join(repr(v) for v in values)})"


class Base(DeclarativeBase):
    pass


class Capture(Base):
    __tablename__ = "captures"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(10))
    original_name: Mapped[str | None] = mapped_column(String(255))
    media_path: Mapped[str | None] = mapped_column(String(500))     # uploaded file, relative to project root
    result_path: Mapped[str | None] = mapped_column(String(500))    # annotated image / video
    status: Mapped[str] = mapped_column(String(12), default="done")
    progress: Mapped[float] = mapped_column(Float, default=0.0)     # 0–1, for videos
    error: Mapped[str | None] = mapped_column(Text)

    model_name: Mapped[str | None] = mapped_column(String(255))
    conf_threshold: Mapped[float | None] = mapped_column(Float)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    frames_processed: Mapped[int | None] = mapped_column(Integer)
    duration_s: Mapped[float | None] = mapped_column(Float)

    captured_at: Mapped[datetime | None] = mapped_column(DateTime)   # EXIF time / live start
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)   # local time

    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    gps_source: Mapped[str | None] = mapped_column(String(10))
    gps_accuracy_m: Mapped[float | None] = mapped_column(Float)

    summary_json: Mapped[str | None] = mapped_column(Text)

    detections: Mapped[list["Detection"]] = relationship(
        back_populates="capture", cascade="all, delete-orphan", passive_deletes=True,
        order_by="Detection.id")

    __table_args__ = (
        CheckConstraint(_in("kind", KINDS), name="ck_capture_kind"),
        CheckConstraint(_in("status", STATUSES), name="ck_capture_status"),
        CheckConstraint("gps_source IS NULL OR " + _in("gps_source", GPS_SOURCES), name="ck_capture_gps_source"),
        CheckConstraint("(lat IS NULL) = (lon IS NULL)", name="ck_capture_latlon_pair"),
        CheckConstraint("lat IS NULL OR (lat BETWEEN -90 AND 90 AND lon BETWEEN -180 AND 180)",
                        name="ck_capture_latlon_range"),
        Index("ix_captures_created_at", "created_at"),
    )


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    capture_id: Mapped[int] = mapped_column(ForeignKey("captures.id", ondelete="CASCADE"))
    class_code: Mapped[str] = mapped_column(String(3))
    confidence: Mapped[float] = mapped_column(Float)

    # box in pixels of the original image / frame (NULL for video summary rows)
    x1: Mapped[float | None] = mapped_column(Float)
    y1: Mapped[float | None] = mapped_column(Float)
    x2: Mapped[float | None] = mapped_column(Float)
    y2: Mapped[float | None] = mapped_column(Float)

    frame_idx: Mapped[int | None] = mapped_column(Integer)     # first frame the instance was seen
    time_s: Mapped[float | None] = mapped_column(Float)        # seconds from the start of the video / session
    track_id: Mapped[int | None] = mapped_column(Integer)
    frames_seen: Mapped[int | None] = mapped_column(Integer)

    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    gps_source: Mapped[str | None] = mapped_column(String(10))
    gps_accuracy_m: Mapped[float | None] = mapped_column(Float)

    detected_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)  # local time

    capture: Mapped[Capture] = relationship(back_populates="detections")

    __table_args__ = (
        CheckConstraint(_in("class_code", CLASS_CODES), name="ck_detection_class"),
        CheckConstraint("confidence BETWEEN 0 AND 1", name="ck_detection_confidence"),
        CheckConstraint("gps_source IS NULL OR " + _in("gps_source", GPS_SOURCES), name="ck_detection_gps_source"),
        CheckConstraint("(lat IS NULL) = (lon IS NULL)", name="ck_detection_latlon_pair"),
        CheckConstraint("lat IS NULL OR (lat BETWEEN -90 AND 90 AND lon BETWEEN -180 AND 180)",
                        name="ck_detection_latlon_range"),
        Index("ix_detections_capture_id", "capture_id"),
        Index("ix_detections_class_code", "class_code"),
        Index("ix_detections_detected_at", "detected_at"),
    )
