"""
Central project settings: folder paths, class definitions and constants.

Every other module imports from here, so a path or class name only ever
has to be changed in one place.
"""
from pathlib import Path

# ----------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # untouched downloads
INTERIM_DIR = DATA_DIR / "interim"         # audit tables, hashes, split lists
PROCESSED_DIR = DATA_DIR / "processed"     # final YOLO-format dataset

RDD_RAW_DIR = RAW_DIR / "RDD2022"
YOLO_DATASET_DIR = PROCESSED_DIR / "rdd2022_yolo"

CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_AUDIT_DIR = RESULTS_DIR / "data_audit"
DATA_FIG_DIR = RESULTS_DIR / "figures" / "data"

# --------------------------------------------------------------- dataset
# RDD2022 on figshare (DOI 10.6084/m9.figshare.21431547)
FIGSHARE_ARTICLE_ID = 21431547
FIGSHARE_ZIP_FILE_ID = 38030910
FIGSHARE_ZIP_URL = f"https://ndownloader.figshare.com/files/{FIGSHARE_ZIP_FILE_ID}"

ALL_COUNTRIES = [
    "China_Drone", "China_MotorBike", "Czech", "India",
    "Japan", "Norway", "United_States",
]
# Norway (10.6 GB, very wide high-resolution images) and China_Drone
# (top-down aerial view) are excluded by default — see docs/ROADMAP.md.
DEFAULT_COUNTRIES = ["Japan", "India", "Czech", "United_States", "China_MotorBike"]

# ---------------------------------------------------------------- classes
# Order matters: the list index is the YOLO class id.
CLASS_CODES = ["D00", "D10", "D20", "D40"]
CLASS_NAMES = {
    "D00": "longitudinal_crack",
    "D10": "transverse_crack",
    "D20": "alligator_crack",
    "D40": "pothole",
}
CLASS_TO_ID = {code: i for i, code in enumerate(CLASS_CODES)}

# One fixed colour per class, used by every figure, bounding-box drawing and
# (later) the map markers, so a class always looks the same everywhere.
# Colour-blind-checked categorical palette, slots 1-4 in fixed order.
CLASS_COLORS_HEX = {
    "D00": "#2a78d6",   # blue   — longitudinal crack
    "D10": "#eb6834",   # orange — transverse crack
    "D20": "#1baf7a",   # aqua   — alligator crack
    "D40": "#eda100",   # yellow — pothole
}


def _hex_to_bgr(h: str) -> tuple[int, int, int]:
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return b, g, r


CLASS_COLORS_BGR = {k: _hex_to_bgr(v) for k, v in CLASS_COLORS_HEX.items()}  # OpenCV order

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
SEED = 42

# ------------------------------------------------------------- inference
# The deployed model. Phase 3 decides which trained run this points to.
DEFAULT_WEIGHTS = MODELS_DIR / "yolo26s_640" / "weights" / "best.pt"
MEDIA_RESULTS_DIR = PROJECT_ROOT / "media" / "results"
DEFAULT_CONF = 0.25
