"""
Build the thesis: generate the results chapter from the real result files, number everything,
resolve IEEE citations and write a Word document.

    python scripts/thesis_diagrams.py      # (re)draw the diagrams, if the code changed
    python scripts/build_thesis.py          # -> docs/thesis/build/thesis.docx, thesis.md, BUILD_REPORT.md

Sources (docs/thesis/)
  front.yaml                title page fields, declaration, acknowledgements, abstract
  ch01_*.md … ch08_*.md     chapters; ch07_results.md is GENERATED here from results/ (do not edit)
  references.yaml           verified references in IEEE form

Markdown accepted in the chapters
  # Chapter title / ## Section / ### Subsection   (numbered automatically)
  paragraphs, "* " bullets, "1. " numbered items, pipe tables, **bold**, *italic*, `code`
  ![Caption](path){#fig:label}         figure (path relative to docs/thesis/)
  Table: Caption {#tbl:label}          caption line directly above a table
  @fig:label / @tbl:label              cross-reference -> "Figure 3.2" / "Table 3.1"
  [@key] or [@key1; @key2]             citation -> [1] or [1], [2]
  [PENDING]                            marks text that must be completed (highlighted, listed in the report)

Every number in Chapter 7 is read from files written by the evaluation and experiment scripts;
nothing is typed in by hand. Missing result files leave the section marked [PENDING].
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "docs" / "thesis"
BUILD = THESIS / "build"
RES = ROOT / "results"
MODELS = ["yolo26s", "yolo11s"]


def nice(m: str) -> str:
    """yolo26s -> YOLO26s"""
    return m.replace("yolo", "YOLO")
CLASS_ORDER = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
CLASS_LABEL = {"longitudinal_crack": "D00 longitudinal crack", "transverse_crack": "D10 transverse crack",
               "alligator_crack": "D20 alligator crack", "pothole": "D40 pothole"}


# ====================================================================== Chapter 7 generator
def _j(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _f(v, nd=3):
    return "–" if v is None or (isinstance(v, float) and v != v) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _rel(p: Path) -> str:
    return str(Path("..", "..") / p.relative_to(ROOT))


def results_chapter() -> str:
    L = ["# Results", "",
         "All numbers in this chapter are read automatically from the files written by the evaluation and "
         "experiment scripts (`results/evaluation/`, `results/experiments/`, `models/*/run_summary.json`). "
         "None was typed in by hand.", ""]
    evals = {m: _j(RES / "evaluation" / m / "metrics.json") for m in MODELS}
    runs = {m: _j(ROOT / "models" / f"{m}_640" / "run_summary.json") for m in MODELS}

    # --- training
    L += ["## Training", ""]
    if any(runs.values()):
        L += ["Table: Training runs (validation split, best epoch). {#tbl:training}", "",
              "| Model | Epochs run | Stopped early | Best epoch | Val precision | Val recall | Val mAP@0.5 | Val mAP@0.5:0.95 | Hours |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m, r in runs.items():
            if r:
                v = r["val_metrics_at_best_epoch"]
                L.append(f"| {nice(m)} | {r['epochs_completed']} | {'yes' if r['stopped_early'] else 'no'} | "
                         f"{r['best_epoch_by_val_mAP50-95']} | {_f(v['precision'])} | {_f(v['recall'])} | {_f(v['mAP50'])} | "
                         f"{_f(v['mAP50-95'])} | {_f(r.get('wall_clock_hours'), 1)} |")
        L.append("")
        curves = RES / "figures" / "training" / "training_curves.png"
        if curves.exists():
            L += [f"![Training losses and validation mAP per epoch.]({_rel(curves)}){{#fig:curves}}", ""]
    else:
        L += ["[PENDING] The trained models' run summaries are not installed yet "
              "(`python scripts/install_trained_model.py --model yolo26s`).", ""]

    # --- test results
    L += ["## Test-set results", ""]
    done = {m: e for m, e in evals.items()
            if e and e.get("split") == "test" and not e.get("subset") and e.get("complete") is not False}
    if not done:
        L += ["[PENDING] Test-set evaluation has not been run yet (`python -m src.evaluation.evaluate_yolo`).", ""]
    else:
        n = next(iter(done.values()))["images"]
        L += [f"Both models were evaluated once on the {n:,} images of the test split.", "",
              "Table: Test-set results. P, R and F1 at the F1-optimal confidence. {#tbl:test}", "",
              "| Model | Precision | Recall | F1 | mAP@0.5 | mAP@0.75 | mAP@0.5:0.95 | F1-optimal confidence |",
              "|---|---|---|---|---|---|---|---|"]
        for m, e in done.items():
            L.append(f"| {nice(m)} | {_f(e['precision'])} | {_f(e['recall'])} | {_f(e['f1'])} | {_f(e['mAP50'])} | "
                     f"{_f(e['mAP75'])} | {_f(e['mAP50-95'])} | {_f(e['f1_optimal_confidence'], 2)} |")
        L.append("")
        L += ["### Per-class results", ""]
        for m, e in done.items():
            L += [f"Table: Per-class test results, {nice(m)}. {{#tbl:perclass_{m}}}", "",
                  "| Class | Instances | Precision | Recall | AP@0.5 | AP@0.5:0.95 |", "|---|---|---|---|---|---|"]
            for pc in sorted(e["per_class"], key=lambda r: CLASS_ORDER.index(r["class"]) if r["class"] in CLASS_ORDER else 9):
                if pc["class"] in CLASS_ORDER:
                    L.append(f"| {CLASS_LABEL[pc['class']]} | {pc['instances']} | {_f(pc['precision'])} | "
                             f"{_f(pc['recall'])} | {_f(pc['AP50'])} | {_f(pc['AP50-95'])} |")
            L.append("")
            for fig, cap in (("confusion_matrix_normalized.png", "Normalised confusion matrix (columns: true class)"),
                             ("BoxPR_curve.png", "Precision–recall curves per class")):
                p = RES / "evaluation" / m / fig
                if p.exists():
                    L += [f"![{cap}, {nice(m)}, test split.]({_rel(p)}){{#fig:{fig.split('.')[0].lower()}_{m}}}", ""]
        L += ["### Image-level results and leakage check", "",
              "Table: Image level (\"does the image contain damage?\", confidence 0.25) and leakage check. {#tbl:imagelevel}", "",
              "| Model | Accuracy | Precision | Recall | Specificity | mAP@0.5:0.95 all test images | without near-duplicates (distance ≤ 8) | difference |",
              "|---|---|---|---|---|---|---|---|"]
        for m, e in done.items():
            il, lk = e["image_level"], e["leakage_check"]
            L.append(f"| {nice(m)} | {_f(il['accuracy'])} | {_f(il['precision'])} | {_f(il['recall'])} | "
                     f"{_f(il['specificity'])} | {_f(lk.get('mAP50-95_all'))} | {_f(lk.get('mAP50-95_clean'))} | "
                     f"{_f(lk.get('mAP50-95_difference'))} |")
        lk0 = next(iter(done.values()))["leakage_check"]
        L += ["", f"The leakage check removed {lk0['removed']} of {lk0['all_images']} test images that have a training "
                  "image within perceptual-hash distance 8.", ""]

    # --- speed
    L += ["## Speed on the laptop", ""]
    rows = []
    for m in MODELS:
        for b in sorted((RES / "evaluation" / m).glob("benchmark_*.json")) if (RES / "evaluation" / m).exists() else []:
            bj = _j(b)
            for r in bj["results"]:
                rows.append((m, bj, r))
    if rows:
        L += ["Table: Latency per image at 640 px, batch 1 (median of single images, including pre- and post-processing). {#tbl:speed}", "",
              "| Model | Machine | Device | Median latency (ms) | 95th percentile (ms) | Frames per second | Parameters (M) | GFLOPs |",
              "|---|---|---|---|---|---|---|---|"]
        for m, bj, r in rows:
            L.append(f"| {nice(m)} | {bj['machine']} | {r['device']} | {_f(r['median_ms'], 1)} | {_f(r['p95_ms'], 1)} | "
                     f"{_f(r['fps_from_median'], 1)} | {bj['parameters_M']} | {bj['GFLOPs']} |")
        L.append("")
    else:
        L += ["[PENDING] The latency benchmark has not been run yet (`python -m src.evaluation.benchmark`).", ""]

    # --- experiments
    L += ["## Experiments", ""]
    exp_specs = [
        ("e2_formats", "E2: model formats and precision", "variant",
         ["variant", "file_MB", "mAP50", "mAP50-95", "mAP50-95_change_vs_first", "latency_median_ms", "fps"]),
        ("e3_imgsz", "E3: input size at inference", "imgsz",
         ["imgsz", "mAP50", "mAP50-95"] + [f"AP50-95_{c}" for c in CLASS_ORDER] + ["latency_median_ms"]),
        ("e4_country", "E4: results per country (test split)", "country",
         ["country", "images", "instances", "precision", "recall", "mAP50", "mAP50-95"]),
        ("e5_robustness", "E5: robustness to synthetic corruptions (test split)", "corruption",
         ["corruption", "strength", "mAP50", "mAP50-95", "mAP50-95_relative_drop_pct"]),
    ]
    any_exp = False
    for key, title, _, cols in exp_specs:
        data = _j(RES / "experiments" / key / "results.json")
        L += [f"### {title}", ""]
        if not data:
            L += [f"[PENDING] Not run yet (`python -m src.experiments.{key} --weights …`).", ""]
            continue
        any_exp = True
        meta = data["meta"]
        L += [f"Model `{Path(meta['weights']).parent.parent.name}`, {meta['split']} split, {meta['images']} images, "
              f"{meta['machine']}.", "",
              f"Table: {title}. {{#tbl:{key}}}", "",
              "| " + " | ".join(c.replace("_", " ") for c in cols) + " |", "|" + "---|" * len(cols)]
        for r in data["rows"]:
            L.append("| " + " | ".join(_f(r.get(c)) for c in cols) + " |")
        L.append("")
        for png in sorted((RES / "experiments" / key).glob("*.png")):
            L += [f"![{title}: {png.stem.replace('_', ' ')}.]({_rel(png)}){{#fig:{png.stem}}}", ""]
    e6 = RES / "experiments" / "e6_counting" / "results.csv"
    L += ["### E6: counting accuracy on real video", ""]
    if e6.exists():
        with open(e6) as f:
            rows6 = list(csv.DictReader(f))
        L += ["Table: Counts per video and class: manual reference, per-frame sum and tracked counts. {#tbl:e6}", "",
              "| Video | Class | Manual | Per-frame sum | Tracked (k=3) | Error (k=3) |", "|---|---|---|---|---|---|"]
        for r in rows6:
            L.append(f"| {r['video']} | {r['class']} | {r['manual']} | {r['per_frame_sum']} | {r['tracked_k3']} | {r['error_tracked_k3']} |")
        L.append("")
    else:
        L += ["[PENDING] Needs the author's own road videos and manual counts (`python -m src.experiments.e6_counting`).", ""]
    return "\n".join(L) + "\n"


# ====================================================================== markdown processing
FIG_RE = re.compile(r"^!\[(?P<cap>.*?)\]\((?P<path>[^)]+)\)(\{#(?P<label>fig:[\w-]+)\})?\s*$")
TBLCAP_RE = re.compile(r"^Table:\s*(?P<cap>.*?)\s*(\{#(?P<label>tbl:[\w-]+)\})?\s*$")
CITE_RE = re.compile(r"\[(@[\w-]+(?:\s*;\s*@[\w-]+)*)\]")
XREF_RE = re.compile(r"@((?:fig|tbl):[\w-]+)")


class Book:
    def __init__(self, refs: dict):
        self.refs = refs
        self.order: list[str] = []
        self.labels: dict[str, str] = {}
        self.warnings: list[str] = []
        self.pending: list[str] = []

    def cite(self, m: re.Match) -> str:
        nums = []
        for k in re.findall(r"@([\w-]+)", m.group(1)):
            if k not in self.refs:
                self.warnings.append(f"unknown citation key: {k}")
                nums.append("?")
                continue
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        ints = sorted(n for n in nums if isinstance(n, int))
        # IEEE: [1], [2] ; three or more consecutive -> [1]–[3]
        parts, i = [], 0
        while i < len(ints):
            j = i
            while j + 1 < len(ints) and ints[j + 1] == ints[j] + 1:
                j += 1
            parts.append(f"[{ints[i]}]–[{ints[j]}]" if j - i >= 2 else ", ".join(f"[{n}]" for n in ints[i:j + 1]))
            i = j + 1
        return ", ".join(parts + ["[?]"] * nums.count("?"))


def number_chapters(chapters: list[tuple[str, str]], book: Book) -> list[dict]:
    """Parse chapters into blocks with numbering; first pass collects figure/table labels."""
    out = []
    for ci, (name, text) in enumerate(chapters, start=1):
        fig_n = tbl_n = 0
        h2 = h3 = 0
        for line in text.splitlines():
            if (m := FIG_RE.match(line)) and m.group("label"):
                fig_n += 1
                book.labels[m.group("label")] = f"Figure {ci}.{fig_n}"
            elif (m := TBLCAP_RE.match(line)) and m.group("label"):
                tbl_n += 1
                book.labels[m.group("label")] = f"Table {ci}.{tbl_n}"
        out.append({"index": ci, "name": name, "text": text})
    return out


def blocks(text: str):
    """Yield (kind, data) blocks from the restricted markdown."""
    lines = text.splitlines()
    i = 0
    para: list[str] = []

    def flush():
        nonlocal para
        if para:
            yield_ = ("p", " ".join(s.strip() for s in para))
            para = []
            return [yield_]
        return []

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            yield from flush()
            i += 1
            continue
        if s.startswith("```"):
            yield from flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            yield ("code", "\n".join(code))
            i += 1
            continue
        if m := re.match(r"^(#{1,3})\s+(.*)$", s):
            yield from flush()
            yield (f"h{len(m.group(1))}", m.group(2).strip())
            i += 1
            continue
        if m := FIG_RE.match(s):
            yield from flush()
            yield ("fig", (m.group("cap"), m.group("path"), m.group("label")))
            i += 1
            continue
        if m := TBLCAP_RE.match(s):
            yield from flush()
            yield ("tblcap", (m.group("cap"), m.group("label")))
            i += 1
            continue
        if s.startswith("|"):
            yield from flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            yield ("table", rows)
            continue
        if m := re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)$", line):
            yield from flush()
            items = []
            while i < len(lines) and (mm := re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)$", lines[i])):
                text = mm.group(3)
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() and \
                        not re.match(r"^\s*([*-]|\d+\.)\s+", lines[i]):
                    text += " " + lines[i].strip()
                    i += 1
                items.append((len(mm.group(1)) // 2, mm.group(2), text))
            yield ("list", items)
            continue
        para.append(line)
        i += 1
    yield from flush()


def resolve_inline(s: str, book: Book) -> str:
    s = CITE_RE.sub(book.cite, s)

    def xref(m):
        lab = m.group(1)
        if lab not in book.labels:
            book.warnings.append(f"unknown cross-reference: {lab}")
            return f"[{lab}?]"
        return book.labels[lab]
    return XREF_RE.sub(xref, s)


# ====================================================================== Word output
def build_docx(front: dict, chapters: list[dict], book: Book, out: Path) -> list[str]:
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt, RGBColor

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.54))

    def set_font(style, size, bold=None, italic=None):
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        if bold is not None:
            style.font.bold = bold
        if italic is not None:
            style.font.italic = italic
        rpr = style.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(a), "Times New Roman")

    st = doc.styles
    set_font(st["Normal"], 12)
    st["Normal"].paragraph_format.line_spacing = 1.5
    st["Normal"].paragraph_format.space_after = Pt(6)
    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        set_font(st[name], size, bold=True, italic=False)
        st[name].paragraph_format.space_before = Pt(18 if name == "Heading 1" else 12)
        st[name].paragraph_format.space_after = Pt(6)
        st[name].paragraph_format.keep_with_next = True
    from docx.enum.style import WD_STYLE_TYPE
    for cap in ("Figure Caption", "Table Caption"):
        s = st.add_style(cap, WD_STYLE_TYPE.PARAGRAPH)
        s.base_style = st["Normal"]
        set_font(s, 10, italic=False)
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        s.paragraph_format.line_spacing = 1.15
        s.paragraph_format.space_after = Pt(10)
    s = st.add_style("Reference", WD_STYLE_TYPE.PARAGRAPH)
    s.base_style = st["Normal"]
    set_font(s, 10)
    s.paragraph_format.left_indent = Cm(1.0)
    s.paragraph_format.first_line_indent = Cm(-1.0)
    s.paragraph_format.line_spacing = 1.15
    s.paragraph_format.space_after = Pt(4)

    pending_runs: list[str] = []

    def add_runs(p, text: str, size=None):
        text = resolve_inline(text, book)
        # tokens: **bold**, *italic*, `code`, [PENDING]
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[PENDING\])", text):
            if not tok:
                continue
            if tok.startswith("**") and tok.endswith("**"):
                r = p.add_run(tok[2:-2]); r.bold = True
            elif tok.startswith("`") and tok.endswith("`"):
                r = p.add_run(tok[1:-1]); r.font.name = "Courier New"; r.font.size = Pt(10)
            elif tok == "[PENDING]":
                r = p.add_run("[PENDING]"); r.bold = True
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
                pending_runs.append(text[:90])
            elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
                r = p.add_run(tok[1:-1]); r.italic = True
            else:
                r = p.add_run(tok)
            if size:
                r.font.size = Pt(size)

    def field(p, instr: str, placeholder: str):
        r = p.add_run()
        for tag, attr in (("w:fldChar", "begin"),):
            e = OxmlElement(tag); e.set(qn("w:fldCharType"), attr); r._r.append(e)
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r._r.append(it)
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "separate"); r._r.append(e)
        r2 = p.add_run(placeholder); r2.italic = True
        r3 = p.add_run()
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r3._r.append(e)

    def page_break():
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    unconfirmed = {front[k] for k in front.get("to_confirm") or [] if k in front}

    def centered(text, size=12, bold=False, space=6):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        r = p.add_run(text); r.bold = bold; r.font.size = Pt(size)
        if "[" in text or any(u and u in text for u in unconfirmed):
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        return p

    # ---------------- title page
    centered(front["university"], 14, True, 2)
    centered(front["department"], 12, False, 48)
    centered(front["title"], 18, True, 36)
    centered("A project report submitted in partial fulfilment of the requirements for the degree of", 12)
    centered(front["degree"], 12, True, 48)
    centered("Submitted by", 12, False, 2)
    centered(front["student_name"], 13, True, 2)
    centered(f"ID: {front['student_id']}", 12, False, 36)
    centered("Supervised by", 12, False, 2)
    centered(front["supervisor"], 13, True, 48)
    centered(front["date"], 12)
    page_break()

    def front_section(title, body):
        h = doc.add_paragraph(style="Heading 1"); h.add_run(title)
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(p, body.strip())
        page_break()

    front_section("Declaration", front["declaration"])
    front_section("Acknowledgements", front["acknowledgements"])
    front_section("Abstract", front["abstract"])

    for title, instr in (("Table of contents", 'TOC \\o "1-3" \\h \\z \\u'),
                         ("List of figures", 'TOC \\h \\z \\t "Figure Caption,1"'),
                         ("List of tables", 'TOC \\h \\z \\t "Table Caption,1"')):
        h = doc.add_paragraph(style="Heading 1"); h.add_run(title)
        field(doc.add_paragraph(), instr, "Right-click here and choose Update Field (or press F9) to build this list.")
        page_break()

    # ---------------- chapters
    for ch in chapters:
        ci = ch["index"]
        h2 = h3 = 0
        pending_table_caption = None
        first_h1 = True
        for kind, data in blocks(ch["text"]):
            if kind == "h1":
                if not first_h1:
                    continue
                first_h1 = False
                h = doc.add_paragraph(style="Heading 1")
                h.add_run(f"Chapter {ci}: {data}")
            elif kind == "h2":
                h2 += 1; h3 = 0
                doc.add_paragraph(style="Heading 2").add_run(f"{ci}.{h2} {data}")
            elif kind == "h3":
                h3 += 1
                doc.add_paragraph(style="Heading 3").add_run(f"{ci}.{h2}.{h3} {data}")
            elif kind == "p":
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_runs(p, data)
            elif kind == "list":
                counters = {}
                for level, marker, text in data:
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Cm(0.9 + 0.8 * level)
                    p.paragraph_format.first_line_indent = Cm(-0.6)
                    p.paragraph_format.space_after = Pt(3)
                    if marker[0].isdigit():
                        counters[level] = counters.get(level, 0) + 1
                        p.add_run(f"{counters[level]}.\t")
                    else:
                        p.add_run("•\t" if level == 0 else "–\t")
                    add_runs(p, text)
            elif kind == "code":
                for ln in data.splitlines():
                    p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.9)
                    p.paragraph_format.line_spacing = 1.0
                    r = p.add_run(ln); r.font.name = "Courier New"; r.font.size = Pt(9)
            elif kind == "fig":
                cap, path, label = data
                img = (THESIS / path).resolve()
                if img.exists():
                    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.keep_with_next = True
                    p.add_run().add_picture(str(img), width=Inches(6.0))
                else:
                    book.warnings.append(f"missing figure file: {path}")
                    p = doc.add_paragraph(); add_runs(p, f"[PENDING] Figure file missing: `{path}`")
                c = doc.add_paragraph(style="Figure Caption")
                add_runs(c, (book.labels.get(label, "Figure") + ". " if label else "") + cap)
            elif kind == "tblcap":
                pending_table_caption = data
            elif kind == "table":
                if pending_table_caption:
                    cap, label = pending_table_caption
                    c = doc.add_paragraph(style="Table Caption")
                    c.paragraph_format.keep_with_next = True
                    add_runs(c, (book.labels.get(label, "Table") + ". " if label else "") + cap)
                    pending_table_caption = None
                ncol = max(len(r) for r in data)
                t = doc.add_table(rows=len(data), cols=ncol)
                t.style = "Table Grid"
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                for ri, row in enumerate(data):
                    for cj in range(ncol):
                        cell = t.cell(ri, cj)
                        cell.text = ""
                        cp = cell.paragraphs[0]
                        cp.paragraph_format.line_spacing = 1.0
                        cp.paragraph_format.space_after = Pt(0)
                        txt = row[cj] if cj < len(row) else ""
                        add_runs(cp, f"**{txt}**" if ri == 0 and txt and not txt.startswith("**") else txt, size=9.5)
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
        page_break()

    # ---------------- references
    h = doc.add_paragraph(style="Heading 1"); h.add_run("References")
    for n, key in enumerate(book.order, start=1):
        p = doc.add_paragraph(style="Reference")
        p.add_run(f"[{n}]\t")
        add_runs(p, " ".join(book.refs[key]["text"].split()))

    # page numbers in the footer, Word asks to update fields (TOC) on opening
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(fp, "PAGE", "1")
    settings = doc.settings.element
    upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true"); settings.append(upd)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return pending_runs


def build_markdown(front: dict, chapters: list[dict], book: Book) -> str:
    out = [f"# {front['title']}", "", f"_{front['degree']}_ · {front['student_name']} · {front['date']}", "",
           "## Abstract", "", front["abstract"].strip(), ""]
    for ch in chapters:
        ci, h2, h3 = ch["index"], 0, 0
        first = True
        for kind, data in blocks(ch["text"]):
            if kind == "h1" and first:
                out += [f"# Chapter {ci}: {data}", ""]; first = False
            elif kind == "h2":
                h2 += 1; h3 = 0; out += [f"## {ci}.{h2} {data}", ""]
            elif kind == "h3":
                h3 += 1; out += [f"### {ci}.{h2}.{h3} {data}", ""]
            elif kind == "p":
                out += [resolve_inline(data, book), ""]
            elif kind == "list":
                for level, marker, text in data:
                    out.append("  " * level + ("1. " if marker[0].isdigit() else "* ") + resolve_inline(text, book))
                out.append("")
            elif kind == "code":
                out += ["```", data, "```", ""]
            elif kind == "fig":
                cap, path, label = data
                rel = Path("..") / path
                out += [f"![{book.labels.get(label, 'Figure')}. {resolve_inline(cap, book)}]({rel})", ""]
            elif kind == "tblcap":
                cap, label = data
                out += [f"**{book.labels.get(label, 'Table')}.** {resolve_inline(cap, book)}", ""]
            elif kind == "table":
                out.append("| " + " | ".join(resolve_inline(c, book) for c in data[0]) + " |")
                out.append("|" + "---|" * len(data[0]))
                for r in data[1:]:
                    out.append("| " + " | ".join(resolve_inline(c, book) for c in r) + " |")
                out.append("")
    out += ["# References", ""]
    for n, key in enumerate(book.order, start=1):
        out.append(f"[{n}] {' '.join(book.refs[key]['text'].split())}  ")
    return "\n".join(out) + "\n"


def main() -> None:
    front = yaml.safe_load((THESIS / "front.yaml").read_text())
    refs = yaml.safe_load((THESIS / "references.yaml").read_text())
    (THESIS / "ch07_results.md").write_text(
        "<!-- GENERATED by scripts/build_thesis.py from results/ - do not edit by hand -->\n" + results_chapter())
    files = sorted(THESIS.glob("ch0*.md"))
    book = Book(refs)
    chapters = number_chapters([(f.stem, f.read_text()) for f in files], book)

    md = build_markdown(front, chapters, book)          # also fixes citation order
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "thesis.md").write_text(md)
    order_after_md = list(book.order)
    pending_runs = build_docx(front, chapters, book, BUILD / "thesis.docx")
    assert book.order == order_after_md, "citation order changed between outputs"

    pending = [ln.strip()[:120] for f in files for ln in f.read_text().splitlines() if "[PENDING]" in ln]
    placeholders = [f"front.yaml: {k} = {v}" for k, v in front.items() if isinstance(v, str) and v.startswith("[")]
    placeholders += [f"front.yaml: confirm {k} = {front[k]} (filled in from indirect evidence)"
                     for k in front.get("to_confirm") or [] if k in front]
    unused = [k for k in refs if k not in book.order]
    words = len(re.sub(r"[|#*`>\-]", " ", md).split())
    report = ["# Thesis build report", "",
              f"* Chapters: {len(chapters)}; about {words:,} words; references cited: {len(book.order)} of {len(refs)}",
              f"* Output: `docs/thesis/build/thesis.docx` (open in Word, then update fields: Ctrl/Cmd+A, F9)", "",
              "## Still to complete", ""] + [f"* {p}" for p in pending + placeholders] + \
             ["", "## Warnings", ""] + ([f"* {w}" for w in sorted(set(book.warnings))] or ["* none"]) + \
             ["", "## References in references.yaml not cited", ""] + ([f"* {k}" for k in unused] or ["* none"])
    (BUILD / "BUILD_REPORT.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
