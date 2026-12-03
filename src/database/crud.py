"""
Create / read / update / delete helpers used by the web application.

Every function takes an open SQLAlchemy Session as its first argument and commits
its own change, so callers stay short:

    with SessionLocal() as db:
        cap = create_capture(db, kind="image", original_name="a.jpg")
        add_detections(db, cap.id, [{"class_code": "D40", "confidence": 0.81, ...}])
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from src.database.models import CLASS_CODES, KINDS, Capture, Detection


# ------------------------------------------------------------------ captures
def create_capture(db: Session, **fields) -> Capture:
    cap = Capture(**fields)
    db.add(cap)
    db.commit()
    db.refresh(cap)
    return cap


def get_capture(db: Session, capture_id: int) -> Capture | None:
    return db.get(Capture, capture_id)


def update_capture(db: Session, capture_id: int, **fields) -> Capture | None:
    cap = db.get(Capture, capture_id)
    if cap is None:
        return None
    for k, v in fields.items():
        setattr(cap, k, v)
    db.commit()
    return cap


def delete_capture(db: Session, capture_id: int) -> Capture | None:
    """Delete a capture and (via ON DELETE CASCADE) its detections. Returns the deleted row."""
    cap = db.get(Capture, capture_id)
    if cap is None:
        return None
    db.delete(cap)
    db.commit()
    return cap


def list_captures(db: Session, kind: str | None = None, ids: list[int] | None = None,
                  limit: int = 50) -> list[Capture]:
    q = select(Capture).options(joinedload(Capture.detections)).order_by(Capture.id.desc())
    if kind:
        q = q.where(Capture.kind == kind)
    if ids:
        q = q.where(Capture.id.in_(ids))
    return list(db.scalars(q.limit(limit)).unique())


# ---------------------------------------------------------------- detections
def add_detections(db: Session, capture_id: int, rows: list[dict]) -> int:
    db.add_all([Detection(capture_id=capture_id, **r) for r in rows])
    db.commit()
    return len(rows)


@dataclass
class DetectionFilter:
    classes: list[str] = field(default_factory=lambda: list(CLASS_CODES))
    min_conf: float = 0.0
    kind: str | None = None               # image / video / live / None = all
    date_from: date | None = None
    date_to: date | None = None           # inclusive
    located_only: bool = False            # only rows with GPS

    @classmethod
    def from_params(cls, classes: str | None = None, min_conf: str | float | None = None,
                    kind: str | None = None, date_from: str | None = None, date_to: str | None = None,
                    located_only: bool = False) -> "DetectionFilter":
        """Build a filter from query-string values; invalid values fall back to 'no filter'."""
        picked = [c for c in (classes or "").split(",") if c in CLASS_CODES] if classes is not None else []
        try:
            mc = min(max(float(min_conf), 0.0), 1.0) if min_conf not in (None, "") else 0.0
        except ValueError:
            mc = 0.0

        def _d(s):
            try:
                return date.fromisoformat(s) if s else None
            except ValueError:
                return None
        return cls(classes=picked if classes is not None else list(CLASS_CODES), min_conf=mc,
                   kind=kind if kind in KINDS else None, date_from=_d(date_from), date_to=_d(date_to),
                   located_only=located_only)

    def as_text(self) -> str:
        parts = ["classes " + (", ".join(self.classes) if self.classes else "none"),
                 f"confidence ≥ {self.min_conf:.2f}"]
        if self.kind:
            parts.append(f"source {self.kind}")
        if self.date_from or self.date_to:
            parts.append(f"dates {self.date_from or '…'} to {self.date_to or '…'}")
        if self.located_only:
            parts.append("with location only")
        return "; ".join(parts)


def query_detections(db: Session, f: DetectionFilter, limit: int | None = None) -> list[Detection]:
    q = (select(Detection).join(Capture).options(joinedload(Detection.capture))
         .where(Detection.class_code.in_(f.classes or ["__none__"]))
         .where(Detection.confidence >= f.min_conf)
         .order_by(Detection.detected_at.desc(), Detection.id.desc()))
    if f.kind:
        q = q.where(Capture.kind == f.kind)
    if f.date_from:
        q = q.where(Detection.detected_at >= datetime.combine(f.date_from, time.min))
    if f.date_to:
        q = q.where(Detection.detected_at < datetime.combine(f.date_to + timedelta(days=1), time.min))
    if f.located_only:
        q = q.where(Detection.lat.is_not(None))
    if limit:
        q = q.limit(limit)
    return list(db.scalars(q))


# --------------------------------------------------------------------- stats
def stats(db: Session) -> dict:
    by_class = dict(db.execute(select(Detection.class_code, func.count()).group_by(Detection.class_code)).all())
    by_kind = dict(db.execute(select(Capture.kind, func.count()).group_by(Capture.kind)).all())
    total_det = sum(by_class.values())
    located = db.scalar(select(func.count()).select_from(Detection).where(Detection.lat.is_not(None))) or 0
    return {
        "captures": sum(by_kind.values()),
        "captures_by_kind": {k: by_kind.get(k, 0) for k in KINDS},
        "detections": total_det,
        "detections_by_class": {c: by_class.get(c, 0) for c in CLASS_CODES},
        "located": located,
        "located_share": (located / total_det) if total_det else None,
        "processing": db.scalar(select(func.count()).select_from(Capture)
                                .where(Capture.status.in_(["queued", "processing"]))) or 0,
    }
