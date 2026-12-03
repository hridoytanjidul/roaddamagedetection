"""
CSV and PDF reports of stored detections.

    rows = query_detections(db, DetectionFilter(...))
    csv_text = detections_csv(rows)
    pdf_bytes = detections_pdf(rows, filter_text="...", model_name="yolo26s best.pt")
"""
from __future__ import annotations

import csv
import io
from collections import Counter
from datetime import datetime

from src.config import CLASS_CODES, CLASS_COLORS_HEX, CLASS_NAMES

CSV_COLUMNS = ["detection_id", "capture_id", "source", "file", "detected_at", "class_code", "class_name",
               "confidence", "latitude", "longitude", "gps_source", "gps_accuracy_m",
               "frame", "time_s", "track_id", "frames_seen", "x1", "y1", "x2", "y2"]


def _row(d) -> dict:
    c = d.capture
    return {
        "detection_id": d.id, "capture_id": d.capture_id, "source": c.kind, "file": c.original_name or "",
        "detected_at": d.detected_at.isoformat(sep=" ", timespec="seconds") if d.detected_at else "",
        "class_code": d.class_code, "class_name": CLASS_NAMES.get(d.class_code, ""),
        "confidence": round(d.confidence, 4),
        "latitude": d.lat if d.lat is not None else "", "longitude": d.lon if d.lon is not None else "",
        "gps_source": d.gps_source or "", "gps_accuracy_m": "" if d.gps_accuracy_m is None else round(d.gps_accuracy_m, 1),
        "frame": "" if d.frame_idx is None else d.frame_idx, "time_s": "" if d.time_s is None else d.time_s,
        "track_id": "" if d.track_id is None else d.track_id,
        "frames_seen": "" if d.frames_seen is None else d.frames_seen,
        **{k: "" if getattr(d, k) is None else round(getattr(d, k), 1) for k in ("x1", "y1", "x2", "y2")},
    }


def detections_csv(rows) -> str:
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    wr.writeheader()
    for d in rows:
        wr.writerow(_row(d))
    return buf.getvalue()


def detections_pdf(rows, filter_text: str = "", model_name: str = "", max_rows: int = 400) -> bytes:
    """A4 report: summary per class, then a table of the detections (newest first)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="Road damage report", author="Road Damage Detection FYP")
    ss = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=ss["Normal"], fontSize=8.5, leading=11, textColor=colors.HexColor("#4a5056"))
    story = [Paragraph("Road damage report", ss["Title"]),
             Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M}", small)]
    if model_name:
        story.append(Paragraph(f"Detection model: {model_name}", small))
    if filter_text:
        story.append(Paragraph(f"Filters: {filter_text}", small))
    story.append(Spacer(1, 6 * mm))

    counts = Counter(d.class_code for d in rows)
    located = sum(1 for d in rows if d.lat is not None)
    summary = [["Class", "Damage type", "Detections"]]
    summary += [[c, CLASS_NAMES[c].replace("_", " "), str(counts.get(c, 0))] for c in CLASS_CODES]
    summary += [["", "Total", str(len(rows))], ["", "With GPS location", str(located)]]
    t = Table(summary, colWidths=[20 * mm, 60 * mm, 30 * mm], hAlign="LEFT")
    style = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9), ("FONT", (0, 1), (-1, -1), "Helvetica", 9),
             ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#2b3036")),
             ("LINEABOVE", (0, len(CLASS_CODES) + 1), (-1, len(CLASS_CODES) + 1), 0.4, colors.HexColor("#9aa1a8")),
             ("ALIGN", (2, 0), (2, -1), "RIGHT"), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    for i, c in enumerate(CLASS_CODES, start=1):
        style.append(("TEXTCOLOR", (0, i), (0, i), colors.HexColor(CLASS_COLORS_HEX[c])))
        style.append(("FONT", (0, i), (0, i), "Helvetica-Bold", 9))
    t.setStyle(TableStyle(style))
    story += [t, Spacer(1, 4 * mm),
              Paragraph("Location is the position of the capturing device (photo GPS, the browser's GPS in "
                        "live mode, a GPS track matched to a video by time, or coordinates typed in by the "
                        "user), not a measured position of the damage itself. Detections without GPS are "
                        "listed but cannot be mapped.", small),
              Spacer(1, 6 * mm)]

    head = ["#", "When", "Source", "Class", "Conf.", "Latitude", "Longitude", "GPS"]
    body = []
    for d in rows[:max_rows]:
        body.append([str(d.id), d.detected_at.strftime("%Y-%m-%d %H:%M") if d.detected_at else "",
                     d.capture.kind, d.class_code, f"{d.confidence:.2f}",
                     "" if d.lat is None else f"{d.lat:.6f}", "" if d.lon is None else f"{d.lon:.6f}",
                     d.gps_source or "none"])
    if body:
        dt = Table([head] + body, repeatRows=1, hAlign="LEFT",
                   colWidths=[12 * mm, 30 * mm, 16 * mm, 14 * mm, 14 * mm, 26 * mm, 26 * mm, 18 * mm])
        dt.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8), ("FONT", (0, 1), (-1, -1), "Helvetica", 7.5),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#2b3036")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f2f3")]),
            ("ALIGN", (4, 0), (6, -1), "RIGHT"), ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        story.append(dt)
        if len(rows) > max_rows:
            story.append(Spacer(1, 3 * mm))
            story.append(Paragraph(f"Showing the newest {max_rows} of {len(rows)} detections. "
                                   "Download the CSV for the full list.", small))
    else:
        story.append(Paragraph("No detections match these filters.", ss["Normal"]))
    doc.build(story)
    return buf.getvalue()
