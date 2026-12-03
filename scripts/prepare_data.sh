#!/usr/bin/env bash
# ------------------------------------------------------------------
# Phase 1 — run the whole dataset-preparation pipeline, in order.
# Usage (from the project root):   bash scripts/prepare_data.sh
# Every step can also be run on its own:  python -m src.data_prep.<step>
# ------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

echo "== 1/7 download (selected countries only) ==";  $PY -m src.data_prep.download
echo "== 2/7 audit images + annotations ==";          $PY -m src.data_prep.audit
echo "== 3/7 exact + near-duplicate detection ==";    $PY -m src.data_prep.dedup "$@"
echo "== 4/7 leakage-safe 70/15/15 split ==";         $PY -m src.data_prep.split
echo "== 5/7 convert to YOLO format ==";              $PY -m src.data_prep.convert
echo "== 6/7 analysis figures + summary ==";          $PY -m src.data_prep.analyze
echo "== 7/7 sample + augmentation previews ==";      $PY -m src.data_prep.visualize && $PY -m src.data_prep.augment_preview
echo "Done. See results/data_audit/ and results/figures/data/"
