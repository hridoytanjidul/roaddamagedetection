"""
Drawing bounding boxes on images (OpenCV).

Used now for ground-truth visualisation, and again in Phase 4 for live
detections, so annotations and predictions always look the same.
"""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from src.config import CLASS_COLORS_BGR, CLASS_NAMES

# Dark text on the light yellow fill, white text on the others (readable contrast).
_DARK_TEXT = {"D40"}


def draw_boxes(img: np.ndarray, boxes: Iterable[tuple], show_names: bool = True) -> np.ndarray:
    """Draw boxes on a copy of a BGR image.

    boxes: iterable of (class_code, x1, y1, x2, y2) or (class_code, x1, y1, x2, y2, confidence)
    """
    out = img.copy()
    scale = max(out.shape[:2]) / 640
    thick = max(1, round(2 * scale))
    font_scale = 0.45 * scale
    for b in boxes:
        code, x1, y1, x2, y2 = b[:5]
        conf = b[5] if len(b) > 5 else None
        color = CLASS_COLORS_BGR.get(code, (200, 200, 200))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, thick, cv2.LINE_AA)
        label = code + (f" {CLASS_NAMES[code].replace('_', ' ')}" if show_names and code in CLASS_NAMES else "")
        if conf is not None:
            label += f" {conf:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thick - 1))
        ty = p1[1] - 4 if p1[1] - th - 6 > 0 else p1[1] + th + 6       # keep label inside image
        cv2.rectangle(out, (p1[0], ty - th - 3), (p1[0] + tw + 4, ty + base - 1), color, -1)
        text_color = (11, 11, 11) if code in _DARK_TEXT else (255, 255, 255)
        cv2.putText(out, label, (p1[0] + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    text_color, max(1, thick - 1), cv2.LINE_AA)
    return out


def draw_hud(img: np.ndarray, lines: list[str], swatches: list[str | None] | None = None) -> np.ndarray:
    """Draw a semi-transparent information panel (FPS, counts, ...) in the top-left corner.
    swatches: optional class code per line; draws a small colour square before that line."""
    scale = max(img.shape[:2]) / 900
    fs, th = 0.5 * scale + 0.15, max(1, round(scale))
    line_h = int(22 * scale + 8)
    width = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0] for t in lines) + int(40 * scale) + 16
    height = line_h * len(lines) + 10
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + width, 8 + height), (25, 25, 25), -1)
    out = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
    for i, text in enumerate(lines):
        y = 8 + line_h * (i + 1)
        x = 16
        code = swatches[i] if swatches and i < len(swatches) else None
        if code in CLASS_COLORS_BGR:
            s = int(12 * scale + 4)
            cv2.rectangle(out, (x, y - s), (x + s, y), CLASS_COLORS_BGR[code], -1)
            x += s + 8
        cv2.putText(out, text, (x, y - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (245, 245, 245), th, cv2.LINE_AA)
    return out
