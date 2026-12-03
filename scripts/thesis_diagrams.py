"""
Draw the thesis diagrams (architecture, pipeline, UML use case and sequence diagrams, ERD) with
Matplotlib, so they need no extra tools and stay in sync with the code.

    python scripts/thesis_diagrams.py          # -> docs/thesis/figures/fig_*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "thesis" / "figures"

INK, INK2, MUTED = "#1e2227", "#4a5056", "#8a9097"
FILL, FILL2, EDGE = "#f3f4f5", "#e4e7ea", "#9aa1a8"
DARK = "#2b3036"
plt.rcParams.update({"font.family": ["Helvetica Neue", "DejaVu Sans"],      # DejaVu supplies → and ─
                     "font.size": 9, "savefig.dpi": 200, "savefig.bbox": "tight"})


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * h / w)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body=None, fill=FILL, edge=EDGE, tcolor=INK, size=9, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", linewidth=1.1,
                                facecolor=fill, edgecolor=edge, linestyle=(0, (4, 3)) if dashed else "-"))
    if body:
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=size, fontweight="bold", color=tcolor)
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=size - 1.3, color=INK2,
                linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, fontweight="bold",
                color=tcolor, linespacing=1.3)


def arrow(ax, p, q, label=None, dashed=False, both=False, lpos=0.5, loff=(0, 1.2), color=INK2, size=7.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=10, linewidth=1.0,
                                 color=color, linestyle=(0, (4, 3)) if dashed else "-", shrinkA=2, shrinkB=2))
    if label:
        mx, my = p[0] + (q[0] - p[0]) * lpos + loff[0], p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=size, color=INK2,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ------------------------------------------------------------------ architecture
def architecture():
    fig, ax = canvas(10, 8.8)
    # training side (Kaggle)
    box(ax, 1, 50, 26, 20, "Training (Kaggle, 2× T4 GPU)",
        "Phase 1 dataset (YOLO format)\nUltralytics YOLO26s / YOLO11s\n100 epochs, 640 px\n→ best.pt", dashed=True)
    box(ax, 1, 24, 26, 20, "Data preparation (Mac)",
        "RDD2022 download (range requests)\naudit · pHash de-duplication\ngrouped stratified split\nVOC → YOLO conversion")
    arrow(ax, (14, 44), (14, 50), "dataset")
    # app machine boundary
    ax.add_patch(Rectangle((31, 3), 67, 67, facecolor="none", edgecolor=DARK, linewidth=1.4))
    ax.text(32.5, 67.5, "Inspection computer (Apple M1 laptop)", fontsize=9, fontweight="bold", color=DARK, va="top")
    box(ax, 35, 46, 28, 17, "Web browser",
        "Dashboard · Photos · Video\nLive camera · Map · Reports\n(HTML, JS, Leaflet)")
    box(ax, 67, 46, 28, 17, "FastAPI backend",
        "page routes + JSON API\nupload handling, validation\nCSV / PDF reports")
    box(ax, 35, 23, 28, 17, "Detection engine",
        "YOLO model (PyTorch, MPS)\nByteTrack + unique counting\nvideo worker thread, GPU lock")
    box(ax, 67, 23, 28, 17, "Location services",
        "EXIF GPS · browser GPS\nGPX / NMEA track matching\nhaversine merging")
    box(ax, 35, 6, 28, 12, "SQLite database", "captures 1 ─< detections")
    box(ax, 67, 6, 28, 12, "Media files", "uploads, marked images,\nmarked videos, CSV")
    arrow(ax, (63, 54.5), (67, 54.5), both=True)
    ax.text(65, 57.5, "HTTP", ha="center", fontsize=7.5, color=INK2)
    arrow(ax, (75, 46), (55, 40), "detect", lpos=0.45)
    arrow(ax, (85, 46), (81, 40), "positions", lpos=0.5, loff=(4, 0))
    arrow(ax, (49, 23), (49, 18), "rows", loff=(3, -1))
    arrow(ax, (81, 23), (81, 18), "files", loff=(3, -1))
    arrow(ax, (27, 60), (35, 32), "best.pt", lpos=0.55, loff=(-3, 0))
    # external
    box(ax, 35, 77, 18, 9, "Phone / dashcam", None, fill="white", size=8.5)
    box(ax, 57, 77, 18, 9, "GPS logger\n(GPX / NMEA)", None, fill="white", size=8.5)
    box(ax, 79, 77, 19, 9, "OpenStreetMap\ntile server", None, fill="white", size=8.5, dashed=True)
    arrow(ax, (44, 77), (46, 63), "photos, video,\ncamera frames", lpos=0.18, loff=(-9, -1.5))
    arrow(ax, (66, 77), (79, 63), "GPS track file", lpos=0.42, loff=(-8, -1))
    arrow(ax, (88, 77), (56, 63), "map tiles (internet)", lpos=0.06, loff=(5, -1.2), dashed=True)
    save(fig, "fig_architecture.png")


# ------------------------------------------------------------------ data pipeline
def pipeline():
    fig, ax = canvas(10, 2.6)
    steps = [("download", "5 countries\nCRC-32 checked"), ("audit", "corrupt files,\nboxes, labels"),
             ("dedup", "MD5 + pHash\nthreshold 6"), ("split", "grouped, stratified\n70 / 15 / 15"),
             ("convert", "VOC XML →\nYOLO txt"), ("verify", "counts match\nthe split")]
    w, gap = 14.2, 2.4
    for i, (t, b) in enumerate(steps):
        x = 1 + i * (w + gap)
        box(ax, x, 4, w, 17, t, b)
        if i:
            arrow(ax, (x - gap, 12.5), (x, 12.5))
    save(fig, "fig_data_pipeline.png")


# ------------------------------------------------------------------ use cases
def actor(ax, x, y, name):
    ax.add_patch(Ellipse((x, y + 7), 3.2, 3.2, facecolor="white", edgecolor=INK, linewidth=1.1))
    ax.plot([x, x], [y + 5.4, y + 1], color=INK, linewidth=1.1)
    ax.plot([x - 3, x + 3], [y + 3.8, y + 3.8], color=INK, linewidth=1.1)
    ax.plot([x, x - 2.5], [y + 1, y - 3], color=INK, linewidth=1.1)
    ax.plot([x, x + 2.5], [y + 1, y - 3], color=INK, linewidth=1.1)
    ax.text(x, y - 5, name, ha="center", va="top", fontsize=8.5, fontweight="bold", color=INK)


def use_cases():
    fig, ax = canvas(10, 6.6)
    ax.add_patch(Rectangle((20, 2), 60, 62, facecolor="none", edgecolor=DARK, linewidth=1.3))
    ax.text(21.5, 62, "Road damage detection and mapping system", fontsize=9, fontweight="bold", color=DARK, va="top")
    cases = [(50, 55, "Check road photos"), (50, 47.5, "Check a video (+ GPS track)"), (50, 40, "Run live camera"),
             (50, 32.5, "View damage map / heatmap"), (50, 25, "Filter and export reports\n(CSV, PDF)"),
             (50, 16.5, "Delete a capture"), (50, 8.5, "Train and evaluate model")]
    for x, y, t in cases:
        ax.add_patch(Ellipse((x, y), 34, 6.2, facecolor=FILL, edgecolor=EDGE, linewidth=1.0))
        ax.text(x, y, t, ha="center", va="center", fontsize=8.2, color=INK)
    actor(ax, 8, 38, "Road inspector")
    actor(ax, 92, 10, "Developer /\nresearcher")
    actor(ax, 92, 44, "Phone GPS /\nGPS logger")
    for _, y, _ in cases[:6]:
        ax.plot([11, 33], [41, y], color=MUTED, linewidth=0.8)
    ax.plot([89, 67], [11, 8.5], color=MUTED, linewidth=0.8)
    for y in (47.5, 40):
        ax.plot([89, 67], [47, y], color=MUTED, linewidth=0.8)
    save(fig, "fig_use_case.png")


# ------------------------------------------------------------------ sequence diagrams
def sequence(name, parts, msgs, height=7.0, title=None):
    fig, ax = canvas(10, height)
    top = 100 * height / 10 - 3
    xs = {p: 8 + i * (84 / (len(parts) - 1)) for i, p in enumerate(parts)}
    for p, x in xs.items():
        box(ax, x - 8, top - 6, 16, 6, p, None, size=8)
        ax.plot([x, x], [top - 6, 2], color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
    y = top - 10
    weight = [1.8 if a == b else 1.0 for a, b, _, _ in msgs]          # self-calls need more room
    step = (top - 14) / max(sum(weight), 1)
    for (a, b, text, kind), wgt in zip(msgs, weight):
        if a == b:
            x = xs[a]
            ax.plot([x, x + 6, x + 6, x + 0.6], [y, y, y - step * 0.55, y - step * 0.55], color=INK2, linewidth=1.0)
            ax.annotate("", (x + 0.3, y - step * 0.55), (x + 1.5, y - step * 0.55),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0))
            ax.text(x + 7, y - step * 0.27, text, fontsize=7.6, color=INK2, va="center")
        else:
            arrow(ax, (xs[a], y), (xs[b], y), text, dashed=(kind == "return"), size=7.6, loff=(0, 0.5))
        y -= step * wgt
    save(fig, name)


def seq_photo():
    sequence("fig_seq_photo.png", ["Browser", "FastAPI", "Engine (YOLO)", "EXIF reader", "SQLite"], [
        ("Browser", "FastAPI", "POST /image (photos, confidence)", "call"),
        ("FastAPI", "FastAPI", "check type, save upload", "self"),
        ("FastAPI", "Engine (YOLO)", "detect_image(img, conf)", "call"),
        ("Engine (YOLO)", "FastAPI", "boxes, classes, scores", "return"),
        ("FastAPI", "EXIF reader", "read GPS + time", "call"),
        ("EXIF reader", "FastAPI", "lat, lon or none", "return"),
        ("FastAPI", "SQLite", "insert capture + detections", "call"),
        ("FastAPI", "Browser", "marked photo, table, location", "return"),
    ], height=5.6)


def seq_live():
    sequence("fig_seq_live.png", ["Camera + GPS\n(browser)", "live.js", "FastAPI", "Engine\n(YOLO + ByteTrack)", "SQLite"], [
        ("live.js", "FastAPI", "POST /api/live/start", "call"),
        ("FastAPI", "live.js", "session id", "return"),
        ("Camera + GPS\n(browser)", "live.js", "frame + latest GPS fix", "call"),
        ("live.js", "FastAPI", "POST /api/live/frame (JPEG, lat, lon)", "call"),
        ("FastAPI", "Engine\n(YOLO + ByteTrack)", "track(frame)", "call"),
        ("Engine\n(YOLO + ByteTrack)", "Engine\n(YOLO + ByteTrack)", "count track once\nafter 3 frames", "self"),
        ("Engine\n(YOLO + ByteTrack)", "SQLite", "store newly confirmed\ninstance + GPS", "call"),
        ("FastAPI", "live.js", "boxes, counts", "return"),
        ("live.js", "live.js", "draw boxes, next frame", "self"),
        ("live.js", "FastAPI", "POST /api/live/stop", "call"),
        ("FastAPI", "SQLite", "final class (majority vote)", "call"),
    ], height=7.2)


# ------------------------------------------------------------------ video + GPS flow
def video_gps():
    fig, ax = canvas(10, 3.6)
    steps = [("Upload video\n(+ GPS track)", None), ("Detect + track\nevery frame", None),
             ("Unique instances\nfirst / last frame", None), ("Video start time\n(file or typed)", None),
             ("Track position at\nlast-seen moment", None), ("Store lat/lon\n(source 'gpx')", None)]
    w, gap = 14.2, 2.4
    for i, (t, _) in enumerate(steps):
        x = 1 + i * (w + gap)
        box(ax, x, 14, w, 13, t, None, size=8)
        if i:
            arrow(ax, (x - gap, 20.5), (x, 20.5))
    ax.text(50, 8, "No position is stored when the moment falls outside the track or inside a GPS gap longer than 30 s.",
            ha="center", fontsize=8, color=INK2)
    save(fig, "fig_video_gps.png")


# ------------------------------------------------------------------ ERD
def erd():
    from src.database.models import Base
    fig, ax = canvas(10, 6.8)
    tables = Base.metadata.tables
    layout = {"captures": (4, 64), "detections": (56, 64)}
    for name, (x, ytop) in layout.items():
        t = tables[name]
        rows = list(t.columns)
        h = 5 + 2.75 * len(rows)
        ax.add_patch(Rectangle((x, ytop - h), 40, h, facecolor="white", edgecolor=DARK, linewidth=1.2))
        ax.add_patch(Rectangle((x, ytop - 5), 40, 5, facecolor=DARK, edgecolor=DARK))
        ax.text(x + 20, ytop - 2.5, name.upper(), ha="center", va="center", color="white", fontweight="bold")
        for i, c in enumerate(rows):
            yy = ytop - 7 - i * 2.75
            key = "PK" if c.primary_key else ("FK" if c.foreign_keys else "")
            ax.text(x + 1.5, yy, key, fontsize=7, color=INK2, va="center", fontweight="bold")
            ax.text(x + 6, yy, c.name, fontsize=7.4, color=INK, va="center")
            ax.text(x + 38.5, yy, str(c.type).lower(), fontsize=7, color=MUTED, va="center", ha="right")
    # relationship: captures.id 1 ---< detections.capture_id
    y1 = 64 - 7
    y2 = 64 - 7 - 2.75
    ax.plot([44, 50], [y1, y1], color=INK, linewidth=1.1)
    ax.plot([50, 50], [y1, y2], color=INK, linewidth=1.1)
    ax.plot([50, 56], [y2, y2], color=INK, linewidth=1.1)
    ax.plot([45.2, 45.2], [y1 - 1, y1 + 1], color=INK, linewidth=1.1)          # "one"
    for dy in (-1.1, 0, 1.1):                                                       # crow's foot "many"
        ax.plot([53.5, 56], [y2, y2 + dy], color=INK, linewidth=1.1)
    ax.text(50, y1 + 1.2, "1 : N", ha="center", fontsize=7.5, color=INK2)
    save(fig, "fig_erd.png")


if __name__ == "__main__":
    architecture()
    pipeline()
    use_cases()
    seq_photo()
    seq_live()
    video_gps()
    erd()
