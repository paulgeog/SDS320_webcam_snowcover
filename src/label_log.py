# code created by Claude (Anthropic)

"""
label_log.py - save snow labels as versioned PNGs and log how each was made.

    from src.label_log import save_label, update_score, load_log

    path, version = save_label(fn, label, method="pca", params=params,
                               station="Tschuggen", weather="sunny", score=3)

Label PNG : single-channel uint8, 0 = no snow, 1 = snow, 2 = clouds, 255 = ignore,
            saved as <OUTPUT_DIR>/labels/<image stem>_label_vNN.png (local only).
Log CSV   : <ROOT>/logs/label_log.csv, one row per export, never overwritten.
            Holds no imagery, so it can live in the repo.
"""
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import ROOT, LABEL_DIR, WEBCAM_DIR, webcam_path

LOG_PATH = ROOT / "logs" / "label_log.csv"

CORE_COLUMNS = ["image", "version", "timestamp", "label_file", "method",
                "station", "weather", "score", "notes", "git_commit"]


def load_log(log_path=LOG_PATH):
    """Return the log as a DataFrame (empty with core columns if none yet)."""
    log_path = Path(log_path)
    if log_path.exists():
        text = {c: "string" for c in ["method", "station", "weather", "notes", "git_commit"]}
        return pd.read_csv(log_path, dtype=text)
    return pd.DataFrame(columns=CORE_COLUMNS)


def _git_commit():
    """Short hash of the current commit, or '' if git isn't available."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def _to_cell(value):
    """Make a parameter value safe for one CSV cell."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return repr(value)


def save_label(image, label, method, params, station="", weather="", score=None,
               notes="", label_dir=LABEL_DIR, log_path=LOG_PATH):
    """Save `label` as the next version for `image` and append a log row.
    Parameters go into columns prefixed 'p_' (e.g. p_min_value).
    Returns (path to the PNG, version number)."""
    image = Path(image).name
    label = np.asarray(label)
    if label.dtype != np.uint8 or label.ndim != 2:
        raise ValueError(f"label must be a 2D uint8 array, got {label.dtype} {label.shape}")
    if not set(np.unique(label)) <= {0, 1, 2, 255}:
        raise ValueError(f"unexpected label values: {np.unique(label)}")

    log = load_log(log_path)
    existing = log.loc[log["image"] == image, "version"]
    version = int(existing.max()) + 1 if len(existing) else 1

    label_dir = Path(label_dir) / webcam_path(image).parent.relative_to(WEBCAM_DIR)
    label_dir.mkdir(parents=True, exist_ok=True)
    path = label_dir / f"{Path(image).stem}_label_v{version:02d}.png"
    Image.fromarray(label, mode="L").save(path)

    row = {"image": image, "version": version,
           "timestamp": datetime.now().isoformat(timespec="seconds"),
           "label_file": path.name, "method": method, "station": station,
           "weather": weather, "score": score, "notes": notes,
           "git_commit": _git_commit()}
    row.update({f"p_{k}": _to_cell(v) for k, v in params.items()})

    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(log_path, index=False)
    return path, version


def update_score(image, version, score, notes=None, log_path=LOG_PATH):
    """Change the score (and optionally the notes) of an existing log row."""
    log = load_log(log_path)
    hit = (log["image"] == Path(image).name) & (log["version"] == version)
    if not hit.any():
        raise KeyError(f"no log row for {image} v{version:02d}")
    log.loc[hit, "score"] = score
    if notes is not None:
        log.loc[hit, "notes"] = notes
    log.to_csv(log_path, index=False)


def best_labels(min_score=3, log_path=LOG_PATH):
    """Highest-scoring version per image (latest wins ties), score >= min_score."""
    log = load_log(log_path).dropna(subset=["score"])
    log = log[log["score"] >= min_score]
    return (log.sort_values(["score", "version"])
               .groupby("image").tail(1)
               .sort_values("image").reset_index(drop=True))
