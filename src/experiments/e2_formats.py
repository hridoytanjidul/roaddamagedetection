"""
E2 — Model formats and precision on this Mac: how much accuracy is lost, how much speed is gained?

Variants (all from the same trained best.pt)
  pytorch_fp32_mps   the app's default: PyTorch, 32-bit floats, Apple GPU (MPS)
  pytorch_fp16_mps   PyTorch, 16-bit floats, Apple GPU
  pytorch_fp32_cpu   PyTorch on the CPU only (for a machine without a usable GPU)
  onnx_fp32_cpu      exported to ONNX, run with ONNX Runtime on the CPU
  onnx_int8_cpu      ONNX with 8-bit integer weights and activations (static post-training
                     quantisation, calibrated on 200 TRAINING images). The detection head stays
                     in floating point: its output mixes box coordinates (0–640) and class scores
                     (0–1), and one shared 8-bit scale would round every score to zero.

Core ML (Apple's own format, which can use the Neural Engine) is not included: coremltools 9.0
does not support the PyTorch version used here (2.15), and the export fails. This is recorded
as a limitation, not hidden.

Accuracy: Ultralytics validation on a seeded subset of the VALIDATION split (a deployment
decision, so the test split is not used), with square 640x640 letterboxing for every variant
(the exported models have a fixed input shape). Speed: 200 single images, batch 1, median latency.

    python -m src.experiments.e2_formats --weights models/yolo26s_640/weights/best.pt
"""
from __future__ import annotations

import argparse
import random
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from src.config import SEED
from src.experiments.common import (EXP_DIR, add_common_args, check_output, evaluate, flat, meta_for, pick_images,
                                    save, split_images, table)


def export_onnx(weights: Path, work: Path) -> Path:
    from ultralytics import YOLO
    src = work / "model.pt"
    shutil.copy(weights, src)
    return Path(YOLO(str(src)).export(format="onnx", imgsz=640, simplify=True, verbose=False))


def quantize_int8(onnx_fp32: Path, work: Path, n_calib: int = 200) -> Path:
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from ultralytics.data.augment import LetterBox

    pre = work / "model_pre.onnx"
    quant_pre_process(str(onnx_fp32), str(pre))
    graph = onnx.load(str(pre)).graph
    head = max(int(n.name.split("/")[1].split(".")[1]) for n in graph.node if n.name.startswith("/model."))
    exclude = [n.name for n in graph.node if n.name.startswith(f"/model.{head}/")]
    calib = random.Random(SEED).sample(split_images("train"), n_calib)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it, self.lb = iter(calib), LetterBox((640, 640), auto=False)

        def get_next(self):
            p = next(self.it, None)
            if p is None:
                return None
            im = self.lb(image=cv2.imread(str(p)))[:, :, ::-1].transpose(2, 0, 1)[None]
            return {"images": np.ascontiguousarray(im, dtype=np.float32) / 255.0}

    out = work / "model_int8.onnx"
    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv"], nodes_to_exclude=exclude)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E2: formats and precision")
    add_common_args(ap, split_default="val", limit_default=1000)
    ap.add_argument("--bench-n", type=int, default=200)
    args = ap.parse_args()
    out = args.out or EXP_DIR / "e2_formats"
    check_output(args.weights, out)

    import torch
    from ultralytics import YOLO
    from src.evaluation.benchmark import bench

    weights = Path(args.weights)
    images = pick_images(args.split, args.limit)
    rng = np.random.default_rng(SEED)
    bench_imgs = [cv2.imread(str(p)) for p in rng.choice(split_images("test"), args.bench_n, replace=False)]
    has_mps = torch.backends.mps.is_available()

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        onnx32 = export_onnx(weights, work)
        onnx8 = quantize_int8(onnx32, work)
        variants = []
        if has_mps:
            variants += [("pytorch_fp32_mps", weights, "mps", False, 16), ("pytorch_fp16_mps", weights, "mps", True, 16)]
        variants += [("pytorch_fp32_cpu", weights, "cpu", False, 16), ("onnx_fp32_cpu", onnx32, "cpu", False, 1),
                     ("onnx_int8_cpu", onnx8, "cpu", False, 1)]
        rows = []
        for name, path, device, half, batch in variants:
            print(f"\n=== {name} ===")
            model = YOLO(str(path), task="detect")
            # rect=False: every variant sees the same square 640x640 letterboxed input. The exported
            # ONNX models have a fixed input shape and cannot use Ultralytics' rectangular batches,
            # so without this the comparison would mix up format and preprocessing.
            m = evaluate(model, images, args.split, device=device, half=half, batch=batch, rect=False)
            b = bench(model, bench_imgs, device, 640, half=half)
            rows.append({"variant": name, "file_MB": round(path.stat().st_size / 1e6, 1),
                         **flat(m), "latency_median_ms": b["median_ms"], "latency_p95_ms": b["p95_ms"],
                         "fps": b["fps_from_median"]})
    base = rows[0]
    for r in rows:
        r["mAP50-95_change_vs_first"] = round(r["mAP50-95"] - base["mAP50-95"], 4)
        r["speedup_vs_first"] = round(base["latency_median_ms"] / r["latency_median_ms"], 2)

    md = (f"# E2 — model formats on this Mac\n\n{args.split} split, {len(images)} images (seed {SEED}); "
          f"Every variant evaluated with square 640×640 input; latency = median of {args.bench_n} single images "
          f"at 640 px, batch 1.\n\n"
          + table(rows, ["variant", "file_MB", "mAP50", "mAP50-95", "mAP50-95_change_vs_first",
                         "latency_median_ms", "fps", "speedup_vs_first"])
          + "\n\nCore ML could not be tested: coremltools 9.0 does not support PyTorch 2.15.\n")
    save(out, rows, meta_for(weights, args.split, images, bench_images=args.bench_n), md)
    plot(rows, out / "e2_formats.png")


def plot(rows, path: Path) -> None:
    import matplotlib.pyplot as plt
    from src.plot_style import INK, INK_2, apply_style
    apply_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    names = [r["variant"].replace("_", " ") for r in rows]
    y = np.arange(len(rows))
    for ax, key, title, fmt in ((a1, "mAP50-95", "Accuracy (mAP@0.5:0.95)", "{:.3f}"),
                                (a2, "latency_median_ms", "Latency per image (ms, lower is better)", "{:.0f}")):
        vals = [r[key] for r in rows]
        ax.barh(y, vals, color="#2a78d6", height=0.6)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        for yi, v in zip(y, vals):
            ax.annotate(fmt.format(v), (v, yi), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK_2)
    a2.set_yticklabels([])
    fig.suptitle("E2: the same trained model in different formats", x=0.01, ha="left", color=INK,
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
