"""Opening video sources and writing processed videos with OpenCV."""
from __future__ import annotations

from pathlib import Path

import cv2


def open_source(source: str | int) -> cv2.VideoCapture:
    """Open a camera index (0, 1, ...), a video file, or a stream URL
    (for example a phone running an IP-camera app: http://<phone-ip>:8080/video)."""
    src = int(source) if isinstance(source, str) and source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        hint = ("Check the camera index, that no other app is using the camera, and that "
                "macOS allows camera access (System Settings → Privacy & Security → Camera)."
                if isinstance(src, int) else "Check the file path / URL.")
        raise RuntimeError(f"Could not open video source {source!r}. {hint}")
    return cap


def source_fps(cap: cv2.VideoCapture, default: float = 30.0) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if fps and 1 <= fps <= 240 else default


def open_writer(path: str | Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, str]:
    """Create an MP4 writer. Tries H.264 ('avc1', plays in web browsers) first,
    then falls back to MPEG-4 Part 2 ('mp4v', plays in VLC / most desktop players)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if writer.isOpened():
            return writer, fourcc
        writer.release()
    raise RuntimeError(f"OpenCV could not create a video writer for {path}")
