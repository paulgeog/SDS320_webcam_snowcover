import os
import re
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]   # config.py sits in src/, repo root is one level up
load_dotenv(ROOT / ".env")  # explicit path, so it works from notebooks in any folder

WEBCAM_DIR = Path(os.environ["WEBCAM_DIR"])
LABEL_DIR = Path(os.environ["LABEL_DIR"])
TRAIN_DIR = Path(os.environ["TRAIN_DIR"])
LABELLED_DIR = WEBCAM_DIR / "weather_classifier"
OUTPUT_DIR = ROOT / "data" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIX_MASK_DIR = ROOT / "data" / "fixed_masks"

def dataset_dir(name: str):
    return TRAIN_DIR / name

STATIONS = {
    "7050-890711": "Tschuggen",
    "8898-3d15d8": "Prodkamm"
    # add further cameras here if used later
}

FILENAME_RE = re.compile(r"^(?P<code>\d+-[0-9a-f]+)_(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})_")

def webcam_path(filename: str) -> Path:
    """Full path to a raw webcam image, derived from the filename alone."""
    m = FILENAME_RE.match(filename)
    station = STATIONS[m["code"]]
    return WEBCAM_DIR / station / m["month"] / m["day"] / filename

def output_path(filename: str, folder: Path = OUTPUT_DIR, by_station: bool = True) -> Path:
    """Where to save an output file.
    Default: data/outputs/<Station>/filename.
    folder=FIX_MASK_DIR -> data/fixed_masks/<Station>/filename."""
    m = FILENAME_RE.match(filename)
    if m is None or m["code"] not in STATIONS:
        raise ValueError(f"Cannot derive station from filename: {filename}")
    path = Path(folder) / STATIONS[m["code"]] / filename if by_station else Path(folder) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
