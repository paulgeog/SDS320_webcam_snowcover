# file created by Claude (Anthropic)

"""Run the trained weather/daytime classifier (ResNet50, GeoAI TimmClassifier).

Classes: clouds, fog, night, sunny.

Usage in a notebook:
    from src.weather_classifier import classify_weather
    result = classify_weather(path_or_image)
    result["label"], result["probs"]

Preprocessing matches train_weather_classifier: resize to 384 x 96 (bilinear),
scale to 0-1, normalise with the ImageNet mean and std.

Note: on macOS, set OMP_NUM_THREADS=1 (and KMP_DUPLICATE_LIB_OK=TRUE) in the
first notebook cell, before torch is imported anywhere. The defaults set below
only help if this module is imported before torch.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from geoai.timm_train import TimmClassifier

CLASSES = ["clouds", "fog", "night", "sunny"]  # same order as in training
IMG_H, IMG_W = 96, 384
MODEL_NAME = "resnet50"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = REPO_ROOT / "data" / "outputs" / "weather_classifier" / "models"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def find_best_checkpoint(model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    """Return the checkpoint with the highest val_acc in its file name
    (files are named like resnet50_04_0.9612.ckpt; last.ckpt is ignored)."""
    pattern = re.compile(r"[_=](\d+\.\d+)(?:-v\d+)?\.ckpt$")
    ckpts = [p for p in Path(model_dir).glob("*.ckpt") if pattern.search(p.name)]
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint found in {model_dir}")
    return max(ckpts, key=lambda p: float(pattern.search(p.name).group(1)))


@lru_cache(maxsize=2)
def load_model(checkpoint: str | None = None) -> TimmClassifier:
    """Load the classifier once; later calls reuse the loaded model."""
    ckpt = Path(checkpoint) if checkpoint else find_best_checkpoint()
    model = TimmClassifier.load_from_checkpoint(
        ckpt,
        model_name=MODEL_NAME,
        num_classes=len(CLASSES),
        in_channels=3,
        pretrained=False,
        map_location=DEVICE,
    )
    return model.eval().to(DEVICE)


def preprocess(image) -> torch.Tensor:
    """Path, PIL image or (H, W, 3) uint8 array -> normalised (3, 96, 384) tensor."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            im.draft("RGB", (IMG_W * 2, IMG_H * 2))  # same fast decoding as in training
            im = im.convert("RGB").resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
            arr = np.array(im, dtype=np.uint8)
    else:
        im = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
        im = im.convert("RGB").resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
        arr = np.array(im, dtype=np.uint8)
    x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD


@torch.no_grad()
def classify_weather(image, checkpoint: str | None = None) -> dict:
    """Classify one webcam image.

    Returns {"label": "sunny", "probs": {"clouds": 0.01, "fog": 0.00, ...}}.
    """
    model = load_model(str(checkpoint) if checkpoint else None)
    x = preprocess(image).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    return {
        "label": CLASSES[int(probs.argmax())],
        "probs": {c: float(p) for c, p in zip(CLASSES, probs)},
    }


@torch.no_grad()
def classify_weather_batch(paths, checkpoint: str | None = None, batch_size: int = 32) -> pd.DataFrame:
    """Classify many image files; returns one row per file with the label and all probabilities."""
    model = load_model(str(checkpoint) if checkpoint else None)
    paths = [Path(p) for p in paths]
    rows = []
    for i in range(0, len(paths), batch_size):
        batch = paths[i : i + batch_size]
        x = torch.stack([preprocess(p) for p in batch]).to(DEVICE)
        probs = torch.softmax(model(x), dim=1).cpu().numpy()
        for p, pr in zip(batch, probs):
            rows.append(
                {"filename": p.name, "label": CLASSES[int(pr.argmax())],
                 **{f"p_{c}": float(v) for c, v in zip(CLASSES, pr)}}
            )
    return pd.DataFrame(rows)
