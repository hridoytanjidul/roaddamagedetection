"""
The Detector: one small wrapper around a trained YOLO model, used by the image,
video and webcam modules and, later, by the web application.

    from src.inference.detector import Detector
    det = Detector("models/yolo26s_640/weights/best.pt", conf=0.25)
    detections = det.predict(image_bgr)            # list[Detection]
    annotated = det.annotate(image_bgr, detections)

Key settings
------------
conf  — minimum confidence (0–1) for a detection to be kept. Higher means fewer
        false alarms but more missed damage. 0.25 is the Ultralytics default; the
        F1-optimal value from Phase 3 evaluation is a good choice for deployment.
iou   — overlap threshold used to merge duplicate boxes (YOLO11 NMS). YOLO26 is
        NMS-free and does not need it.
imgsz — the network input size; keep the training value (640).
half  — 16-bit inference; on by default on a GPU (faster, same accuracy, see experiment E2).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.config import CLASS_CODES, CLASS_NAMES
from src.inference.drawing import draw_boxes


@dataclass
class Detection:
    class_id: int
    class_code: str          # D00, D10, D20, D40
    class_name: str          # longitudinal_crack, ...
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("confidence", "x1", "y1", "x2", "y2"):
            d[k] = round(d[k], 4 if k == "confidence" else 1)
        return d


def auto_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Detector:
    def __init__(self, weights: str | Path, conf: float = 0.25, iou: float = 0.7,
                 imgsz: int = 640, device: str | None = None, half: bool | None = None):
        from ultralytics import YOLO

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"Model weights not found: {weights}\n"
                "Train a model (Phase 2) or pass --weights pointing to a best.pt file.")
        self.weights = weights
        self.model = YOLO(str(weights))
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.device = device or auto_device()
        # 16-bit inference on a GPU: experiment E2 measured it about 20 % faster on the Apple M1 GPU with no
        # loss of accuracy. CPUs gain nothing from it, so they stay at 32-bit.
        self.half = (self.device != "cpu") if half is None else bool(half and self.device != "cpu")
        self.names = self.model.names                       # {id: name}
        # map model class ids to our D-codes when the model was trained on our 4 classes
        ours = [CLASS_NAMES[c] for c in CLASS_CODES]
        self._codes = {i: (CLASS_CODES[ours.index(n)] if n in ours else n)
                       for i, n in self.names.items()}

    # ------------------------------------------------------------------ helpers
    def _to_detections(self, result) -> list[Detection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(cls)
        out = []
        for (x1, y1, x2, y2), c, k, tid in zip(xyxy, conf, cls, ids):
            code = self._codes[int(k)]
            out.append(Detection(int(k), code, CLASS_NAMES.get(code, str(self.names[int(k)])),
                                 float(c), float(x1), float(y1), float(x2), float(y2),
                                 None if tid is None else int(tid)))
        return out

    def _kwargs(self) -> dict:
        return dict(conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, half=self.half,
                    verbose=False)

    # --------------------------------------------------------------------- API
    def predict(self, image_bgr: np.ndarray) -> list[Detection]:
        """Detect damage in one BGR image (as read by cv2.imread)."""
        return self._to_detections(self.model.predict(image_bgr, **self._kwargs())[0])

    def track(self, frame_bgr: np.ndarray, tracker: str = "bytetrack.yaml") -> list[Detection]:
        """Detect + track across consecutive video frames. Each object keeps a track_id."""
        return self._to_detections(self.model.track(frame_bgr, persist=True, tracker=tracker,
                                                    **self._kwargs())[0])

    def reset_tracker(self) -> None:
        """Forget all tracks (call before processing a new, unrelated video)."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()

    @staticmethod
    def counts(detections: list[Detection]) -> dict[str, int]:
        out = {c: 0 for c in CLASS_CODES}
        for d in detections:
            out[d.class_code] = out.get(d.class_code, 0) + 1
        return out

    @staticmethod
    def annotate(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
        return draw_boxes(image_bgr, [(d.class_code, d.x1, d.y1, d.x2, d.y2, d.confidence)
                                      for d in detections])


# ------------------------------------------------------- shared CLI options
def add_detector_args(ap) -> None:
    from src.config import DEFAULT_CONF, DEFAULT_WEIGHTS
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="trained model (best.pt)")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF, help="minimum confidence 0-1")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (YOLO11)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="'mps', 'cpu' or '0' (default: auto)")
    ap.add_argument("--fp32", action="store_true", help="use 32-bit inference on the GPU (default: 16-bit)")


def detector_from_args(args) -> Detector:
    return Detector(args.weights, conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=args.device,
                    half=False if getattr(args, "fp32", False) else None)
