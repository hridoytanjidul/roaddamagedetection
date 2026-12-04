"""
Fill the Results section of the showcase site (site/index.html) from the real result files.

    python scripts/build_site_results.py

Replaces everything between <!-- RESULTS:START --> and <!-- RESULTS:END --> with tables built
from results/evaluation/<model>/metrics.json and benchmark_*.json. Nothing is typed by hand.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site" / "index.html"
MODELS = ["yolo26s", "yolo11s"]


def nice(m: str) -> str:
    """yolo26s -> YOLO26s"""
    return m.replace("yolo", "YOLO")
LABEL = {"longitudinal_crack": ("D00", "longitudinal crack", "c-d00"),
         "transverse_crack": ("D10", "transverse crack", "c-d10"),
         "alligator_crack": ("D20", "alligator crack", "c-d20"), "pothole": ("D40", "pothole", "c-d40")}


def f(v, nd=3):
    return "–" if v is None else f"{v:.{nd}f}"


VARIANT = {"pytorch_fp32_mps": "PyTorch, 32-bit, Apple GPU", "pytorch_fp16_mps": "PyTorch, 16-bit, Apple GPU",
           "pytorch_fp32_cpu": "PyTorch, 32-bit, CPU", "onnx_fp32_cpu": "ONNX, 32-bit, CPU",
           "onnx_int8_cpu": "ONNX, 8-bit integer, CPU"}


def experiments_html() -> str | None:
    """Tables for experiments E2-E5, read from results/experiments/*/results.json."""
    exp = ROOT / "results" / "experiments"
    load = lambda k: json.loads((exp / k / "results.json").read_text()) if (exp / k / "results.json").exists() else None
    e2, e3, e4, e5 = (load(k) for k in ("e2_formats", "e3_imgsz", "e4_country", "e5_robustness"))
    if not any((e2, e3, e4, e5)):
        return None
    out = ['<p>Run on the chosen model, YOLO26s, on the same laptop (Apple M1). Settings that decide how the app runs '
           'the model were measured on validation images; the others on test images.</p>']
    if e2:
        out.append('<h4>Formats and precision</h4><table class="results"><caption>Same model, different formats '
                   f'({e2["meta"]["images"]:,} validation images, identical 640 × 640 input)</caption><thead><tr>'
                   '<th scope="col">Format</th><th scope="col">File size</th><th scope="col">mAP@0.5:0.95</th>'
                   '<th scope="col">Milliseconds</th><th scope="col">Frames per second</th></tr></thead><tbody>')
        for r in e2["rows"]:
            out.append(f'<tr><th scope="row">{VARIANT.get(r["variant"], r["variant"])}</th><td>{r["file_MB"]} MB</td>'
                       f'<td>{f(r["mAP50-95"])}</td><td>{f(r["latency_median_ms"], 1)}</td><td>{f(r["fps"], 1)}</td></tr>')
        out.append('</tbody></table><p class="small">16-bit on the GPU is faster at the same accuracy, so the app uses it. '
                   'The 8-bit model is a third of the size and the fastest option without a GPU.</p>')
    if e3:
        out.append('<h4>Input size</h4><table class="results"><caption>The 640-pixel model run at other sizes '
                   f'({e3["meta"]["images"]:,} validation images)</caption><thead><tr><th scope="col">Input size</th>'
                   '<th scope="col">mAP@0.5:0.95</th><th scope="col">Pothole AP@0.5:0.95</th>'
                   '<th scope="col">Milliseconds</th></tr></thead><tbody>')
        for r in e3["rows"]:
            out.append(f'<tr><th scope="row">{r["imgsz"]} px</th><td>{f(r["mAP50-95"])}</td>'
                       f'<td>{f(r.get("AP50-95_pothole"))}</td><td>{f(r["latency_median_ms"], 1)}</td></tr>')
        out.append('</tbody></table>')
    if e4:
        out.append('<h4>Per country</h4><table class="results"><caption>Test images split by RDD2022 subset</caption>'
                   '<thead><tr><th scope="col">Subset</th><th scope="col">Images</th><th scope="col">mAP@0.5</th>'
                   '<th scope="col">mAP@0.5:0.95</th></tr></thead><tbody>')
        for r in e4["rows"]:
            name = "All subsets" if r["country"] == "all countries" else r["country"].replace("_", " ")
            out.append(f'<tr><th scope="row">{html.escape(name)}</th><td>{r["images"]:,}</td><td>{f(r["mAP50"])}</td>'
                       f'<td>{f(r["mAP50-95"])}</td></tr>')
        out.append('</tbody></table><p class="small">Accuracy depends far more on where the images come from than on '
                   'which of the two models is used.</p>')
    if e5:
        rows = e5["rows"]
        clean = rows[0]["mAP50-95"]
        names = [n for n in dict.fromkeys(r["corruption"] for r in rows) if n != "clean"]
        out.append('<h4>Bad conditions (synthetic)</h4><table class="results"><caption>Drop in mAP@0.5:0.95 from the '
                   f'clean score ({f(clean)}) at three strengths, {e5["meta"]["images"]:,} test images</caption><thead><tr>'
                   '<th scope="col">Condition</th><th scope="col">Mild</th><th scope="col">Medium</th>'
                   '<th scope="col">Strong</th></tr></thead><tbody>')
        for n in names:
            d = {r["strength"]: r["mAP50-95_relative_drop_pct"] for r in rows if r["corruption"] == n}
            label = {"jpeg": "JPEG compression", "noise": "Sensor noise", "low_light": "Low light",
                     "motion_blur": "Motion blur"}.get(n, n.replace("_", " ").capitalize())
            out.append(f'<tr><th scope="row">{label}</th>'
                       + "".join(f"<td>−{d[k]:.0f} %</td>" if d.get(k) is not None else "<td>–</td>" for k in (1, 2, 3))
                       + "</tr>")
        out.append('</tbody></table><p class="small">Motion blur harms detection most; fog hardly at all. These are '
                   'simulated conditions, an indication rather than real-world accuracy.</p>')
    return "\n".join(out)


def main() -> None:
    evals = {}
    for m in MODELS:
        p = ROOT / "results" / "evaluation" / m / "metrics.json"
        if p.exists():
            e = json.loads(p.read_text())
            if e.get("split") == "test" and not e.get("subset") and e.get("complete") is not False:
                evals[m] = e
    if not evals:
        raise SystemExit("No test-set evaluation found; nothing to publish.")
    first = next(iter(evals.values()))
    out = [f'<p>Measured once on the <b>{first["images"]:,} test images</b>, which the models never saw during '
           'training or model selection. P, R and F1 are at the confidence that maximises F1.</p>',
           '<table class="results"><caption>Test-set results</caption><thead><tr><th scope="col">Model</th>'
           '<th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th>'
           '<th scope="col">mAP@0.5</th><th scope="col">mAP@0.5:0.95</th></tr></thead><tbody>']
    for m, e in evals.items():
        out.append(f'<tr><th scope="row">{nice(m)}</th><td>{f(e["precision"])}</td><td>{f(e["recall"])}</td>'
                   f'<td>{f(e["f1"])}</td><td>{f(e["mAP50"])}</td><td>{f(e["mAP50-95"])}</td></tr>')
    out.append("</tbody></table>")
    for m, e in evals.items():
        out.append(f'<table class="results"><caption>Per damage type, {nice(m)}</caption><thead><tr>'
                   '<th scope="col">Type</th><th scope="col">Instances</th><th scope="col">Precision</th>'
                   '<th scope="col">Recall</th><th scope="col">AP@0.5</th><th scope="col">AP@0.5:0.95</th></tr></thead><tbody>')
        for pc in e["per_class"]:
            if pc["class"] in LABEL:
                code, name, cls = LABEL[pc["class"]]
                out.append(f'<tr><th scope="row"><span class="sw {cls}"></span><b>{code}</b> {name}</th>'
                           f'<td>{pc["instances"]:,}</td><td>{f(pc["precision"])}</td><td>{f(pc["recall"])}</td>'
                           f'<td>{f(pc["AP50"])}</td><td>{f(pc["AP50-95"])}</td></tr>')
        out.append("</tbody></table>")
        lk = e.get("leakage_check", {})
        if lk.get("mAP50-95_clean") is not None:
            out.append(f'<p class="small">Leakage check, {nice(m)}: mAP@0.5:0.95 is {f(lk["mAP50-95_all"])} on all test '
                       f'images and {f(lk["mAP50-95_clean"])} without the {lk["removed"]} test images that have a similar '
                       'training image.</p>')
    bench = []
    for m in evals:
        for b in sorted((ROOT / "results" / "evaluation" / m).glob("benchmark_*.json")):
            bj = json.loads(b.read_text())
            for r in bj["results"]:
                bench.append((m, bj["machine"], r))
    if bench:
        out.append('<table class="results"><caption>Speed per image at 640 px (median)</caption><thead><tr>'
                   '<th scope="col">Model</th><th scope="col">Machine</th><th scope="col">Device</th>'
                   '<th scope="col">Milliseconds</th><th scope="col">Frames per second</th></tr></thead><tbody>')
        for m, machine, r in bench:
            dev = {"mps": "Apple GPU (MPS)", "cpu": "CPU"}.get(r["device"], r["device"])
            out.append(f'<tr><th scope="row">{nice(m)}</th><td>{html.escape(machine)}</td><td>{dev}</td>'
                       f'<td>{f(r["median_ms"], 1)}</td><td>{f(r["fps_from_median"], 1)}</td></tr>')
        out.append("</tbody></table>")
    page = SITE.read_text()
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a not in page or b not in page:
        raise SystemExit("Markers not found in site/index.html")
    page = page[:page.index(a) + len(a)] + "\n" + "\n".join(out) + "\n" + page[page.index(b):]
    ex = experiments_html()
    c, d = "<!-- EXPERIMENTS:START -->", "<!-- EXPERIMENTS:END -->"
    if ex and c in page and d in page:
        page = page[:page.index(c) + len(c)] + "\n" + ex + "\n" + page[page.index(d):]
    SITE.write_text(page)
    print(f"Results section updated from {', '.join(evals)}.")


if __name__ == "__main__":
    main()
