"""
Shared evaluation code for the segmentation models.

Used by notebooks/03_segmentation/3-4_testing (one model) and 3-4b_testing_ensemble
(several models combined), so both score and plot in exactly the same way.

Folder layout the functions expect:

    data_root / geotiff / <split> / {images,labels} / <stem>.tif   full images and labels (wrap-padded)
    out_dir / predictions / <split> / <stem>.tif                   class map, fixed masks applied
    out_dir / probabilities / <split> / <stem>.tif                 one band per class (optional)
    out_dir / disagreement / <split> / <stem>.tif                  1 where ensemble members differ (optional)

data_root is a dataset folder (TRAIN_DIR/<dataset>). out_dir is a run folder
(TRAIN_DIR/<dataset>/models/<run>) or an ensemble folder (TRAIN_DIR/ensembles/<name>).
Scores and figures are written into out_dir.

Class values: 0 = ignore (sky, buildings), 1 = no snow, 2 = snow, 3 = cloud/fog
"""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, to_rgba
from matplotlib.patches import Patch

from .config import STATIONS, FILENAME_RE
from .snow_detection import _fixed_mask, _load_mask


CLASS_NAMES = ["ignore", "no snow", "snow", "cloud/fog"]
CLASS_COLOURS = ["magenta", "saddlebrown", "cyan", "yellow"]   # as in napari / the tiling notebooks
NUM_CLASSES = len(CLASS_NAMES)
IGNORE_INDEX = 0
EVAL_CLASSES = [1, 2, 3]
SNOW = 2

ORIG_WIDTH = 4260     # panorama width before wrap padding
WRAP_PAD = 284        # columns appended in 3-1_data_preparation

ERROR_TYPES = [       # (label, prediction, legend text, colour)
    (2, 1, "snow → no snow (missed snow)", "#1f3fff"),
    (1, 2, "no snow → snow (false snow)", "#00e5ff"),
    (2, 3, "snow → cloud/fog (missed snow, false cloud/fog)", "#ff00ff"),
    (3, 1, "cloud/fog → no snow (missed cloud/fog)", "#ff8c00"),
    (3, 2, "cloud/fog → snow (missed cloud/fog, false snow)", "#00c040"),
    (1, 3, "no snow → cloud/fog (false cloud/fog)", "#ffff00"),
]
IGNORE_ERROR_COLOUR = "#ffffff"
DISAGREEMENT_COLOUR = "#ff2020"


# ---------------------------------------------------------------------------
# Reading files
# ---------------------------------------------------------------------------

def list_tifs(folder):
    """All .tif files in a folder, skipping macOS '._' helper files."""
    return sorted(p for p in Path(folder).glob("*.tif") if not p.name.startswith("._"))


def fixed_ignore(stem, height, kinds=("sky", "perm_build")):
    """True where a fixed mask excludes the pixel, wrap-padded like the GeoTIFFs (H x 4544)."""
    station = STATIONS[FILENAME_RE.match(stem)["code"]]
    ignore = np.zeros((height, ORIG_WIDTH), dtype=bool)
    for kind in kinds:
        ignore |= _load_mask(_fixed_mask(station, kind), True, (height, ORIG_WIDTH), kind)
    return np.concatenate([ignore, ignore[:, :WRAP_PAD]], axis=1)


def read_band(path):
    """First band, cropped back to the original panorama width."""
    with rasterio.open(path) as src:
        return src.read(1)[:, :ORIG_WIDTH].astype(np.int64)


def read_probs(path, crop=True):
    """Class probabilities as (classes, H, W), each pixel summing to 1."""
    with rasterio.open(path) as src:
        p = src.read().astype(np.float32)
    assert p.shape[0] == NUM_CLASSES, f"expected {NUM_CLASSES} bands, found {p.shape[0]}: {Path(path).name}"
    if crop:
        p = p[:, :, :ORIG_WIDTH]
    if p.min() < 0:                                  # raw scores instead of probabilities -> softmax
        p = np.exp(p - p.max(axis=0, keepdims=True))
    return p / np.maximum(p.sum(axis=0, keepdims=True), 1e-9)   # also covers values stored as 0-255


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def confusion(lab, pred):
    """Confusion matrix of two 1-D class arrays (rows = label, columns = prediction)."""
    return np.bincount(NUM_CLASSES * lab + pred, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


def scores(cm):
    """Per-class IoU and F1 from a confusion matrix (rows = label, columns = prediction)."""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)
    return iou, f1


def score_images(data_root, out_dir, splits, have_probs=False, uncertain_below=0.6, disagreement=False):
    """Score every prediction in out_dir against its label.

    Returns the per-image table and a dict split -> summed confusion matrix.
    have_probs adds the confidence columns, disagreement adds 'share disagreement'.
    """
    data_root, out_dir = Path(data_root), Path(out_dir)
    cms, rows = {}, []
    for split in splits:
        cm_split = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for img_path in list_tifs(data_root / "geotiff" / split / "images"):
            lab = read_band(data_root / "geotiff" / split / "labels" / img_path.name)
            pred = read_band(out_dir / "predictions" / split / img_path.name)
            assert lab.shape == pred.shape, f"shape mismatch: {img_path.name}"

            valid = lab != IGNORE_INDEX
            cm = confusion(lab[valid], pred[valid])
            cm_split += cm
            iou, _ = scores(cm)
            row = {
                "split": split,
                "image": img_path.stem,
                "accuracy": np.trace(cm) / cm.sum(),
                **{f"IoU {CLASS_NAMES[c]}": iou[c] for c in EVAL_CLASSES},
                "snow share label": (lab[valid] == SNOW).mean(),
                "snow share pred": (pred[valid] == SNOW).mean(),
                "pred as ignore": (pred[valid] == IGNORE_INDEX).mean(),
            }
            if have_probs:
                conf = read_probs(out_dir / "probabilities" / split / img_path.name).max(axis=0)[valid]
                correct = lab[valid] == pred[valid]
                row["confidence correct"] = conf[correct].mean() if correct.any() else np.nan
                row["confidence wrong"] = conf[~correct].mean() if (~correct).any() else np.nan
                row["share uncertain"] = (conf < uncertain_below).mean()
            if disagreement:
                differ = read_band(out_dir / "disagreement" / split / img_path.name) > 0
                row["share disagreement"] = differ[valid].mean()
            rows.append(row)
        cms[split] = cm_split
    return pd.DataFrame(rows).round(3), cms


def score_splits(cms):
    """Per-split table from the summed confusion matrices (pixels of all images pooled)."""
    summary = []
    for split, cm in cms.items():
        iou, f1 = scores(cm)
        summary.append({
            "split": split,
            "accuracy": np.trace(cm) / cm.sum(),
            "mIoU": np.nanmean(iou[EVAL_CLASSES]),
            **{f"IoU {CLASS_NAMES[c]}": iou[c] for c in EVAL_CLASSES},
            **{f"F1 {CLASS_NAMES[c]}": f1[c] for c in EVAL_CLASSES},
        })
    return pd.DataFrame(summary).round(3)


def plot_confusion(cms, out_dir, n_images=None):
    """Row-normalised confusion matrix over all splits; saved as test_confusion_matrix.png / .csv."""
    out_dir = Path(out_dir)
    cm_all = sum(cms.values())
    m = cm_all[1:, :]                               # labels 1-3, predictions 0-3
    with np.errstate(invalid="ignore", divide="ignore"):
        m_norm = m / m.sum(1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(m_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m_norm[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=30)
    ax.set_yticks(range(len(EVAL_CLASSES)), CLASS_NAMES[1:])
    ax.set_xlabel("prediction")
    ax.set_ylabel("label")
    title = " + ".join(cms)
    ax.set_title(title if n_images is None else f"{title} ({n_images} images)")
    plt.tight_layout()
    fig.savefig(out_dir / "test_confusion_matrix.png", dpi=200, bbox_inches="tight")
    pd.DataFrame(cm_all, index=[f"label {n}" for n in CLASS_NAMES],
                 columns=[f"pred {n}" for n in CLASS_NAMES]).to_csv(out_dir / "test_confusion_matrix.csv")
    plt.show()


def save_scores(per_image, per_split, out_dir):
    """Write test_scores_per_image.csv and test_scores_per_split.csv into out_dir."""
    out_dir = Path(out_dir)
    per_image.to_csv(out_dir / "test_scores_per_image.csv", index=False)
    per_split.to_csv(out_dir / "test_scores_per_split.csv", index=False)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_images(data_root, out_dir, splits, have_probs=False, uncertain_below=0.6, disagreement=False):
    """One figure per image: photo, label, prediction, error map, and optionally the
    uncertainty (have_probs) and where the ensemble members differ (disagreement).
    Saved to out_dir/figures/<split>_<stem>.png."""
    data_root, out_dir = Path(data_root), Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    cmap = ListedColormap(CLASS_COLOURS)
    norm = BoundaryNorm(np.arange(NUM_CLASSES + 1) - 0.5, cmap.N)

    for split in splits:
        for img_path in list_tifs(data_root / "geotiff" / split / "images"):
            with rasterio.open(img_path) as src:
                img = src.read().transpose(1, 2, 0)[:, :ORIG_WIDTH]
            lab = read_band(data_root / "geotiff" / split / "labels" / img_path.name)
            pred = read_band(out_dir / "predictions" / split / img_path.name)
            grey = img.mean(axis=2)

            valid = lab != IGNORE_INDEX
            n_valid = valid.sum()
            err = np.zeros((*lab.shape, 4))              # RGBA, transparent = correct or unlabelled
            handles = []
            for l, p, text, colour in ERROR_TYPES:
                sel = valid & (lab == l) & (pred == p)
                err[sel] = to_rgba(colour)
                handles.append(Patch(color=colour, label=f"{text}: {sel.sum() / n_valid:.1%}"))
            sel = valid & (pred == IGNORE_INDEX)
            err[sel] = to_rgba(IGNORE_ERROR_COLOUR)
            handles.append(Patch(facecolor=IGNORE_ERROR_COLOUR, edgecolor="grey",
                                 label=f"any class → ignore: {sel.sum() / n_valid:.1%}"))

            n_rows = 4 + have_probs + disagreement
            fig, axes = plt.subplots(n_rows, 1, figsize=(16, 2.25 * n_rows))
            axes[0].imshow(img)
            axes[0].set_title(f"{split}: {img_path.stem}")
            axes[1].imshow(lab, cmap=cmap, norm=norm, interpolation="nearest")
            axes[1].set_title("label")
            axes[2].imshow(pred, cmap=cmap, norm=norm, interpolation="nearest")
            axes[2].set_title("prediction")
            axes[3].imshow(grey, cmap="gray", vmin=0, vmax=255)
            axes[3].imshow(err, interpolation="nearest")
            axes[3].set_title(f"errors by type: {1 - (lab[valid] == pred[valid]).mean():.1%} of labelled pixels wrong")
            row = 4
            if have_probs:
                unc = 1 - read_probs(out_dir / "probabilities" / split / img_path.name).max(axis=0)
                unc = np.ma.masked_where(pred == IGNORE_INDEX, unc)
                im = axes[row].imshow(unc, cmap="magma", vmin=0, vmax=0.6, interpolation="nearest")
                axes[row].set_title(f"uncertainty (1 - highest probability): "
                                    f"{(unc[valid] > 1 - uncertain_below).mean():.1%} of labelled pixels uncertain")
                fig.colorbar(im, cax=axes[row].inset_axes([1.01, 0, 0.01, 1]))
                row += 1
            if disagreement:
                differ = read_band(out_dir / "disagreement" / split / img_path.name) > 0
                overlay = np.zeros((*lab.shape, 4))
                overlay[differ] = to_rgba(DISAGREEMENT_COLOUR)
                axes[row].imshow(grey, cmap="gray", vmin=0, vmax=255)
                axes[row].imshow(overlay, interpolation="nearest")
                axes[row].set_title(f"models disagree: {differ[valid].mean():.1%} of labelled pixels")
            for ax in axes:
                ax.axis("off")
            axes[1].legend(handles=[Patch(color=c, label=n) for c, n in zip(CLASS_COLOURS, CLASS_NAMES)],
                           loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
            axes[3].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
            plt.tight_layout()
            fig.savefig(fig_dir / f"{split}_{img_path.stem}.png", dpi=150, bbox_inches="tight")
            plt.show()


# ---------------------------------------------------------------------------
# Optional: stricter snow threshold
# ---------------------------------------------------------------------------

def apply_snow_threshold(pred, prob, t):
    """Snow pixels with a snow probability below t get the more likely of no snow / cloud-fog."""
    out = pred.copy()
    demote = (pred == SNOW) & (prob[SNOW] < t)
    out[demote] = np.where(prob[3] > prob[1], 3, 1)[demote]
    return out


def pooled_scores(data_root, out_dir, split, t=None):
    """Scores over all images of a split; t = snow threshold, None = normal prediction."""
    data_root, out_dir = Path(data_root), Path(out_dir)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for img_path in list_tifs(data_root / "geotiff" / split / "images"):
        lab = read_band(data_root / "geotiff" / split / "labels" / img_path.name)
        pred = read_band(out_dir / "predictions" / split / img_path.name)
        if t is not None:
            pred = apply_snow_threshold(pred, read_probs(out_dir / "probabilities" / split / img_path.name), t)
        valid = lab != IGNORE_INDEX
        cm += confusion(lab[valid], pred[valid])
    iou, _ = scores(cm)
    return {
        "split": split,
        "snow threshold": "argmax" if t is None else t,
        "accuracy": np.trace(cm) / cm.sum(),
        **{f"IoU {CLASS_NAMES[c]}": iou[c] for c in EVAL_CLASSES},
        "snow share label": cm[SNOW].sum() / cm.sum(),
        "snow share pred": cm[:, SNOW].sum() / cm.sum(),
    }


def snow_threshold_table(data_root, out_dir, splits, thresholds):
    """One row per split and threshold, always including the normal prediction ('argmax')."""
    return pd.DataFrame([pooled_scores(data_root, out_dir, s, t)
                         for s in splits for t in [None, *thresholds]]).round(3)
