"""
Phase 4 — Detect road damage in images.

Usage (from the project root)
-----
    python -m src.inference.image photo.jpg
    python -m src.inference.image photos_folder/ --conf 0.3
    python -m src.inference.image photo.jpg --weights models/yolo11s_640/weights/best.pt

Outputs  (media/results/images/<timestamp>/)
    <name>_det.jpg      the image with boxes, class names and confidence scores
    detections.json     every detection (class, confidence, box in pixels) and
                        the count per class, for each image
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from src.config import CLASS_NAMES, IMAGE_EXTENSIONS, MEDIA_RESULTS_DIR
from src.inference.detector import Detector, add_detector_args, detector_from_args


def collect_images(paths: list[str]) -> list[Path]:
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
        elif p.suffix.lower() in IMAGE_EXTENSIONS and p.exists():
            files.append(p)
        else:
            print(f"skipping {p} (not found or not an image)")
    return files


def detect_image(det: Detector, path: Path, out_dir: Path) -> dict:
    img = cv2.imread(str(path))
    if img is None:
        return {"image": str(path), "error": "could not read image"}
    t0 = time.perf_counter()
    dets = det.predict(img)
    ms = (time.perf_counter() - t0) * 1000
    out_path = out_dir / f"{path.stem}_det.jpg"
    cv2.imwrite(str(out_path), det.annotate(img, dets))
    return {"image": str(path), "annotated": str(out_path), "width": img.shape[1], "height": img.shape[0],
            "inference_ms": round(ms, 1), "counts": Detector.counts(dets),
            "total": len(dets), "detections": [d.to_dict() for d in dets]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Road damage detection on images")
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("--out", type=Path, default=None)
    add_detector_args(ap)
    args = ap.parse_args()

    files = collect_images(args.inputs)
    if not files:
        raise SystemExit("No images to process.")
    det = detector_from_args(args)
    out_dir = args.out or MEDIA_RESULTS_DIR / "images" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [detect_image(det, f, out_dir) for f in files]
    (out_dir / "detections.json").write_text(json.dumps(
        {"weights": str(det.weights), "conf": det.conf, "device": det.device, "images": results}, indent=2))

    for r in results:
        if "error" in r:
            print(f"{r['image']}: {r['error']}")
            continue
        found = ", ".join(f"{n} {CLASS_NAMES[c].replace('_', ' ')}" for c, n in r["counts"].items() if n)
        print(f"{Path(r['image']).name}: {r['total']} detections ({found or 'no damage found'}) "
              f"in {r['inference_ms']} ms")
    print(f"\nAnnotated images and detections.json saved in {out_dir}")


if __name__ == "__main__":
    main()
