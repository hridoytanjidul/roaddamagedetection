"""
Road damage detection with the trained YOLO26s model exported to ONNX, using only
onnxruntime, numpy and Pillow (no PyTorch), so it fits in a Vercel serverless function.

Pre- and post-processing follow Ultralytics 8.4 for this export:
  input   1 x 3 x 640 x 640, RGB, 0-1, letterboxed (aspect ratio kept, grey 114 padding)
  output  1 x 8 x 8400: per candidate box  cx, cy, w, h (input pixels) + 4 class scores
  then    confidence threshold, class-aware non-maximum suppression (IoU 0.7), max 300 boxes
The local test tests/test_site_detector.py checks the boxes against the Ultralytics app.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL = Path(__file__).with_name("model.onnx")
SIZE = 640
CLASSES = [("D00", "longitudinal crack"), ("D10", "transverse crack"), ("D20", "alligator crack"), ("D40", "pothole")]
_session = None


def session():
    global _session
    if _session is None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        _session = ort.InferenceSession(str(MODEL), sess_options=opts, providers=["CPUExecutionProvider"])
    return _session


def load_image(data: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im)              # phone photos: apply the stored rotation, like the app
    return im.convert("RGB")


def letterbox(im: Image.Image) -> tuple[np.ndarray, float, float, float]:
    w, h = im.size
    r = min(SIZE / w, SIZE / h)
    nw, nh = round(w * r), round(h * r)
    resized = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    dx, dy = (SIZE - nw) / 2, (SIZE - nh) / 2
    canvas.paste(resized, (int(round(dx - 0.1)), int(round(dy - 0.1))))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, r, int(round(dx - 0.1)), int(round(dy - 0.1))


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][ovr <= iou]
    return keep


def detect(data: bytes, conf: float = 0.25, iou: float = 0.7, max_det: int = 300) -> dict:
    im = load_image(data)
    w, h = im.size
    x, r, px, py = letterbox(im)
    out = session().run(None, {"images": x})[0][0].T          # 8400 x 8
    scores = out[:, 4:]
    cls = scores.argmax(1)
    best = scores[np.arange(len(cls)), cls]
    m = best > conf
    b, s, c = out[m, :4], best[m], cls[m]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    # class-aware NMS: offset boxes by class so different classes never suppress each other
    keep = nms(xyxy + c[:, None] * 7680.0, s, iou)[:max_det]
    dets = []
    for k in keep:
        x1, y1, x2, y2 = xyxy[k]
        x1, x2 = np.clip([(x1 - px) / r, (x2 - px) / r], 0, w)
        y1, y2 = np.clip([(y1 - py) / r, (y2 - py) / r], 0, h)
        code, name = CLASSES[int(c[k])]
        dets.append({"class_code": code, "class_name": name, "confidence": round(float(s[k]), 3),
                     "box": [round(float(v), 1) for v in (x1, y1, x2, y2)]})
    dets.sort(key=lambda d: -d["confidence"])
    counts = {code: sum(d["class_code"] == code for d in dets) for code, _ in CLASSES}
    return {"width": w, "height": h, "detections": dets, "counts": counts, "confidence_threshold": conf}
