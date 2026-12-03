"""
Step 2 — Audit (clean) the raw images and annotations.

What is checked, per image
--------------------------
* the image file decodes completely (catches truncated / corrupt JPEGs)
* an annotation XML exists (images without one are "missing annotation")
* XMLs without an image ("orphan annotation")
* the XML parses, and its recorded size matches the real image size
* every object has a known class (D00, D10, D20, D40); other labels are dropped
  and counted, never silently re-mapped
* every box is clipped to the image; boxes that become thinner than
  MIN_BOX_PX pixels are dropped; exact duplicate boxes are removed
* images whose XML is valid but contains zero objects are kept as
  "background" images (useful negatives that teach the model what intact
  road looks like)

Outputs
-------
  data/interim/images.csv            one row per image (status + metadata)
  data/interim/boxes.csv             one row per *valid* bounding box
  results/data_audit/audit_report.json

Usage
-----
    python -m src.data_prep.audit
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from defusedxml import ElementTree as ET
from PIL import Image
from tqdm import tqdm

from src.config import (CLASS_CODES, DATA_AUDIT_DIR, IMAGE_EXTENSIONS, INTERIM_DIR,
                        PROJECT_ROOT, RDD_RAW_DIR)

MIN_BOX_PX = 2.0


def check_image(path: str) -> tuple[bool, int, int, str]:
    """Fully decode an image. Returns (readable, width, height, error)."""
    try:
        with Image.open(path) as im:
            im.load()
            return True, im.width, im.height, ""
    except Exception as exc:  # noqa: BLE001 — any decode failure means unusable
        return False, 0, 0, f"{type(exc).__name__}: {exc}"


def parse_voc_xml(path: Path) -> tuple[int, int, list[tuple[str, list[float] | None]]]:
    """Return (xml_width, xml_height, [(label, [xmin, ymin, xmax, ymax] or None), ...])."""
    root = ET.parse(path).getroot()
    size = root.find("size")
    w = int(float(size.findtext("width") or 0)) if size is not None else 0
    h = int(float(size.findtext("height") or 0)) if size is not None else 0
    objects = []
    for obj in root.iter("object"):
        label = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        coords = None
        if bb is not None:
            try:
                coords = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            except (TypeError, ValueError):
                coords = None
        objects.append((label, coords))
    return w, h, objects


def clean_box(coords: list[float], width: int, height: int) -> tuple[list[float] | None, bool, bool]:
    """Fix and clip one box. Returns (box or None if unusable, was_clipped, was_swapped)."""
    x1, y1, x2, y2 = coords
    swapped = x1 > x2 or y1 > y2
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    cx1, cy1 = min(max(x1, 0.0), width), min(max(y1, 0.0), height)
    cx2, cy2 = min(max(x2, 0.0), width), min(max(y2, 0.0), height)
    clipped = max(abs(cx1 - x1), abs(cy1 - y1), abs(cx2 - x2), abs(cy2 - y2)) > 0.5
    if cx2 - cx1 < MIN_BOX_PX or cy2 - cy1 < MIN_BOX_PX:
        return None, clipped, swapped
    return [cx1, cy1, cx2, cy2], clipped, swapped


def rel(p: Path | None) -> str:
    return p.relative_to(PROJECT_ROOT).as_posix() if p else ""


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit RDD2022 images and annotations")
    ap.add_argument("--raw", type=Path, default=RDD_RAW_DIR)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    countries = sorted(p.parent.name for p in args.raw.glob("*/train") if p.is_dir())
    if not countries:
        raise SystemExit(f"No <country>/train folders under {args.raw}. Run the download step first.")
    print("Countries found:", ", ".join(countries))

    # ---- pair images with XMLs by file stem -------------------------------------------
    records = []
    for country in countries:
        img_dir = args.raw / country / "train" / "images"
        xml_dir = args.raw / country / "train" / "annotations" / "xmls"
        images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
        xmls = {p.stem: p for p in xml_dir.glob("*.xml")}
        for stem in sorted(images.keys() | xmls.keys()):
            records.append({"image_id": stem, "country": country,
                            "img": images.get(stem), "xml": xmls.get(stem)})

    ids = Counter(r["image_id"] for r in records)
    clashes = [k for k, v in ids.items() if v > 1]
    if clashes:
        raise SystemExit(f"Image ids are not unique across countries, e.g. {clashes[:5]}")

    # ---- decode every image (in parallel) --------------------------------------------
    to_check = [str(r["img"]) for r in records if r["img"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        decoded = dict(zip(to_check, tqdm(pool.map(check_image, to_check, chunksize=64),
                                          total=len(to_check), desc="decode images")))

    # ---- parse XMLs and clean boxes ---------------------------------------------------
    stats = Counter()
    unknown_labels = Counter()
    image_rows, box_rows = [], []
    for r in tqdm(records, desc="parse annotations"):
        row = {"image_id": r["image_id"], "country": r["country"],
               "image_path": rel(r["img"]), "xml_path": rel(r["xml"]),
               "width": 0, "height": 0, "xml_width": 0, "xml_height": 0,
               "size_mismatch": False, "n_boxes": 0, "n_unknown_label": 0,
               "n_invalid_box": 0, "status": "ok", "error": ""}

        if r["img"] is None:
            row["status"] = "orphan_xml"
        else:
            ok, w, h, err = decoded[str(r["img"])]
            row.update(width=w, height=h)
            if not ok:
                row.update(status="corrupt_image", error=err)
            elif r["xml"] is None:
                row["status"] = "missing_xml"

        if row["status"] == "ok":
            try:
                xw, xh, objects = parse_voc_xml(r["xml"])
            except Exception as exc:  # noqa: BLE001
                row.update(status="xml_error", error=f"{type(exc).__name__}: {exc}")
                objects = []
            else:
                row.update(xml_width=xw, xml_height=xh)
                row["size_mismatch"] = bool(xw and xh and (xw, xh) != (row["width"], row["height"]))

            seen = set()
            for label, coords in objects:
                if label not in CLASS_CODES:
                    unknown_labels[label or "<empty>"] += 1
                    row["n_unknown_label"] += 1
                    continue
                if coords is None:
                    row["n_invalid_box"] += 1
                    continue
                box, clipped, swapped = clean_box(coords, row["width"], row["height"])
                stats["boxes_clipped"] += clipped
                stats["boxes_swapped_fixed"] += swapped
                if box is None:
                    row["n_invalid_box"] += 1
                    continue
                key = (label, *(round(v, 1) for v in box))
                if key in seen:
                    stats["duplicate_boxes_removed"] += 1
                    continue
                seen.add(key)
                box_rows.append({"image_id": r["image_id"], "country": r["country"],
                                 "class_code": label, "xmin": box[0], "ymin": box[1],
                                 "xmax": box[2], "ymax": box[3],
                                 "img_w": row["width"], "img_h": row["height"]})
                row["n_boxes"] += 1
        image_rows.append(row)

    images = pd.DataFrame(image_rows)
    boxes = pd.DataFrame(box_rows)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    DATA_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    images.to_csv(INTERIM_DIR / "images.csv", index=False)
    boxes.to_csv(INTERIM_DIR / "boxes.csv", index=False)

    # ---- report ------------------------------------------------------------------------
    ok = images[images.status == "ok"]
    per_country = defaultdict(dict)
    for country, g in images.groupby("country"):
        per_country[country] = {
            "files_total": int(len(g)),
            **{f"status_{k}": int(v) for k, v in g.status.value_counts().items()},
            "usable_images": int((g.status == "ok").sum()),
            "background_images": int(((g.status == "ok") & (g.n_boxes == 0)).sum()),
            "size_mismatch": int(g.size_mismatch.sum()),
            "image_sizes": {f"{w}x{h}": int(n) for (w, h), n in
                            g[g.status == "ok"].groupby(["width", "height"]).size()
                            .sort_values(ascending=False).head(5).items()},
        }
    report = {
        "usable_images": int(len(ok)),
        "background_images": int((ok.n_boxes == 0).sum()),
        "valid_boxes": int(len(boxes)),
        "status_counts": {k: int(v) for k, v in images.status.value_counts().items()},
        "boxes_per_class": {c: int((boxes.class_code == c).sum()) for c in CLASS_CODES} if len(boxes) else {},
        "unknown_labels_dropped": dict(unknown_labels.most_common()),
        "invalid_boxes_dropped": int(images.n_invalid_box.sum()),
        "size_mismatch_images": int(images.size_mismatch.sum()),
        **{k: int(v) for k, v in stats.items()},
        "per_country": per_country,
        "examples_of_errors": images[images.error != ""][["image_id", "status", "error"]]
                              .head(10).to_dict("records"),
    }
    out = DATA_AUDIT_DIR / "audit_report.json"
    out.write_text(json.dumps(report, indent=2))

    print(f"\nUsable images: {report['usable_images']}  "
          f"(background / no damage: {report['background_images']})")
    print("Status counts:", report["status_counts"])
    print("Valid boxes per class:", report["boxes_per_class"])
    print("Unknown labels dropped:", report["unknown_labels_dropped"])
    print(f"Invalid boxes dropped: {report['invalid_boxes_dropped']}, "
          f"clipped: {stats['boxes_clipped']}, duplicates removed: {stats['duplicate_boxes_removed']}, "
          f"XML/image size mismatches: {report['size_mismatch_images']}")
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
