"""
Inference speed benchmark on THIS machine (latency, FPS) plus model size.

For each device: warm up, then time N single-image predictions on test images
at imgsz. The time covers pre-processing + network + post-processing, and
forces the GPU to finish (results copied to the CPU), so it is the real
end-to-end latency an app would see.

Usage
-----
    python -m src.evaluation.benchmark --weights models/yolo26s_640/weights/best.pt --name yolo26s
    python -m src.evaluation.benchmark --weights ... --devices mps cpu --n 200

Output:  results/evaluation/<name>/benchmark_<machine>.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from src.config import RESULTS_DIR, SEED, YOLO_DATASET_DIR


def machine_name() -> str:
    try:
        import subprocess
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        chip = ""
    return chip or platform.processor() or platform.machine()


def bench(model, images: list[np.ndarray], device: str, imgsz: int, warmup: int = 10, half: bool = False) -> dict:
    for img in images[:warmup]:
        model.predict(img, imgsz=imgsz, device=device, half=half, verbose=False)
    times, parts = [], []
    for img in images:
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=imgsz, device=device, half=half, verbose=False)[0]
        _ = r.boxes.xyxy.cpu()          # wait for the GPU to finish
        times.append((time.perf_counter() - t0) * 1000)
        parts.append(r.speed)
    t = np.array(times)
    return {"device": device, "images": len(t), "mean_ms": round(float(t.mean()), 2),
            "median_ms": round(float(np.median(t)), 2), "p95_ms": round(float(np.percentile(t, 95)), 2),
            "fps_from_median": round(1000 / float(np.median(t)), 1),
            "ultralytics_breakdown_median_ms": {k: round(float(np.median([p[k] for p in parts])), 2)
                                                for k in parts[0]}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Latency / FPS benchmark")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--devices", nargs="+", default=None, help="e.g. mps cpu (default: all available)")
    ap.add_argument("--n", type=int, default=200, help="number of timed images")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    weights = Path(args.weights)
    name = args.name or (weights.parent.parent.name if weights.parent.name == "weights" else weights.stem)
    devices = args.devices or (["0"] if torch.cuda.is_available() else []) + \
        (["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]
    paths = sorted((YOLO_DATASET_DIR / "images" / "test").glob("*.jpg"))
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(paths, size=min(args.n, len(paths)), replace=False)
    images = [cv2.imread(str(p)) for p in chosen]

    model = YOLO(str(weights))
    layers, params, _, gflops = model.info(verbose=True)    # only returns values when verbose
    result = {"weights": str(weights), "machine": machine_name(), "os": platform.platform(),
              "torch": torch.__version__, "imgsz": args.imgsz, "parameters_M": round(params / 1e6, 2),
              "GFLOPs": round(float(gflops), 1), "layers": layers, "results": []}
    for d in devices:
        print(f"benchmarking on {d} ...")
        result["results"].append(bench(model, images, d, args.imgsz))
        print(json.dumps(result["results"][-1]))

    out = args.out or RESULTS_DIR / "evaluation" / name
    out.mkdir(parents=True, exist_ok=True)
    tag = machine_name().replace(" ", "_").replace("(", "").replace(")", "") or "machine"
    path = out / f"benchmark_{tag}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
