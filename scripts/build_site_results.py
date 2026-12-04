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
    SITE.write_text(page)
    print(f"Results section updated from {', '.join(evals)}.")


if __name__ == "__main__":
    main()
