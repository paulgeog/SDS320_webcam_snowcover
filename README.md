# SDS320 – Snow cover detection in webcam imagery

Course project for SDS320 Spatial Data Analytics (HS26, UZH).

The goal is to detect snow cover in georeferenced 360° webcam panoramas (Tschuggen station, 4260 × 800 px) with a semantic segmentation model. No labelled data existed at the start, so the labels were created semi-automatically first (threshold and PCA methods after PRACTISE V.2.1, then manual correction), and a U-Net was trained on them.

## Contents
1. [Repository structure](#1-repository-structure)
2. [Setup](#2-setup)
3. [Workflow](#3-workflow)
4. [Conventions](#4-conventions)
5. [References](#5-references)

## 1. Repository structure

```
├── notebooks/
│   ├── 01_weather/          weather/daytime classifier and weather calendar
│   ├── 02_labels/           creating and correcting snow labels
│   ├── 03_segmentation/     data preparation, tiling, training and testing of the segmentation model
│   └── exploration/         earlier experiments (algorithm tinkering, SAM2), not part of the final pipeline
├── src/                     functions imported by the notebooks
│   ├── config.py            paths to local data (read from .env) and path helpers
│   ├── snow_detection.py    threshold and PCA snow classification (Python port of PRACTISE V.2.1)
│   ├── label_log.py         saving versioned label PNGs and logging them in logs/label_log.csv
│   ├── weather_classifier.py running the trained weather classifier
│   └── visualise.py         plotting helpers (overlays, swipe views)
├── logs/
│   └── label_log.csv        one row per exported label: method, parameters, weather, score, notes
├── environment.yml          conda environment
└── .env.example             template for the local paths
```

Notebooks numbered `<stage>-<step>` form the main pipeline are meant to be run in that order. Notebooks without a number are side steps (checks, visualisations, helpers).

## 2. Setup

### 2.1 Local data
Due to a licensing agreement, the Roundshot webcam images cannot be uploaded to GitHub. All images and everything derived from them (labels, training data, model outputs) are therefore stored locally, outside the repository. The paths to these folders are set in a `.env` file:

1. Copy `.env.example` to `.env` (in the repository root).
2. Fill in the three paths:
   - `WEBCAM_DIR`: raw webcam images, organised as `<Station>/MM/DD/<image>.jpg`
   - `LABEL_DIR`: label PNGs created in `02_labels`
   - `TRAIN_DIR`: training datasets (`dataset_v1`, `dataset_v2`, …) with their GeoTIFFs, tiles and models

`src/config.py` reads these paths and provides two helpers:
- `webcam_path(name)` returns the full path of a webcam image from its file name alone, e.g. `Image.open(webcam_path("7050-890711_20260225_1110UTC.jpg"))`
- `output_path(name)` returns a path in `data/outputs/<Station>/`, e.g. `mask.save(output_path("7050-890711_20260225_1110UTC_mask.png"))`

The `data/` folder in the repository (fixed masks in `data/fixed_masks/<Station>/`, outputs in `data/outputs/`) is also excluded from git, as it contains image-derived files.

### 2.2 Environment
Create the conda environment from the repository root:

```bash
conda env create -f environment.yml
conda activate sds320
```

To update an existing environment:

```bash
conda env update -f environment.yml --prune
```

### 2.3 nbstripout
Notebooks are stored **without outputs**, since the outputs contain webcam imagery. nbstripout removes them automatically when committing; your local notebooks keep their outputs. The rule is defined in `.gitattributes`, but has to be activated once per clone (nbstripout is part of the environment):

```bash
nbstripout --install
nbstripout --status    # should report that nbstripout is installed
```

If notebooks were committed before activating the filter, re-stage them:

```bash
git add --renormalize .
git commit -m "Remove notebook outputs"
```

## 3. Workflow

### 3.1 Weather classification (`notebooks/01_weather/`)
| Notebook | Purpose |
|---|---|
| `1-1_weather_classifier` | Trains a ResNet50 classifier (GeoAI) on manually labelled Tschuggen images (Jan–Jun 2026) into clouds, fog, night and sunny. Split into train/val/test by whole days. Checkpoints are saved to `data/outputs/weather_classifier/models/`. |
| `weather_calendar` | Side step: runs the classifier on four daytime images per day and draws a monthly weather calendar, e.g. to pick days for labelling. |

If the classifier is retrained, delete `cache/` and `manifest_split.csv` in `data/outputs/weather_classifier/` whenever `STEP_MIN`, the image size, `CLASSES` or the split change.

### 3.2 Label creation (`notebooks/02_labels/`)
| Notebook | Purpose |
|---|---|
| `2-1_label_creation` | Creates a snow label for one image at a time with the threshold, PCA or zoned PCA method, then exports it as a versioned PNG to `LABEL_DIR` with a row in `logs/label_log.csv`. |
| `2-2_label_editing` | Opens a label version in napari over its image for manual correction and saves the result as a new version. |
| `clean_masks` | Side step: turns hand-drawn fixed masks (sky, buildings, foreground/background zones) into strict two-value masks. |
| `seam_check` | Side step: checks how well the 360° panorama wraps around at its left/right edge. |
| `show_labelled_images` | Side step: shows every image that has at least one label in the log. |

Label values: 0 = no snow, 1 = snow, 2 = clouds/fog, 255 = ignore (sky, permanent buildings).

### 3.3 Segmentation model (`notebooks/03_segmentation/`)
| Notebook | Purpose |
|---|---|
| `3-1_data_preparation` | Converts the labelled images and their labels into GeoTIFF pairs for GeoAI, wrap-padded at the panorama seam. |
| `3-2a_tiling_random` | Random tiles with augmentation for the training set. |
| `3-2b_tiling` | Alternative to `3-2a_tiling_random` Cuts the GeoTIFFs into 512 × 512 tiles on a regular grid. |
| `3-3_training` | Trains a U-Net (ResNet34 encoder, ImageNet weights) with `geoai.train_segmentation_model`. |
| `3-4_testing` | Scores the trained model on the 9 held-out images (val and test, split by whole days). |
| `predict_single_image` | Side step: predicts a single image with a trained model; the prediction can be saved as a label version and corrected in `2-2_label_editing`. |

Class values for training: 0 = ignore, 1 = no snow, 2 = snow, 3 = clouds/fog.

### 3.4 Exploration (`notebooks/exploration/`)
| File | Purpose |
|---|---|
| `labelling_exploration` | First tests of the threshold and PCA algorithms on single images. |
| `training_data` | Attempt to create labels with SAM2 (Segment Anything Model 2), which gave much worse results than the threshold/PCA approach. |
| `SAM2_code.md` | The script used inside the SAM2 repository to create the snow mask. |

## 4. Conventions
- **Imports:** every notebook first adds the repository root to `sys.path`, then imports from `src`, e.g. `from src.config import webcam_path`.
- **Image names:** webcam files are named `<camera code>_<YYYYMMDD>_<HHMM>UTC.jpg` (`7050-890711` = Tschuggen). Pasting the file name is enough, the path is derived via `webcam_path`.
- **Labels are never overwritten:** each export is a new version (`<stem>_label_vNN.png`) with its own row in `logs/label_log.csv`, including the git commit it was made with.

## 5. References
- Härer, S., Bernhardt, M., & Schulz, K. (2016). PRACTISE – Photo Rectification And ClassificaTIon SoftwarE (V.2.1). *Geoscientific Model Development*, 9, 307–321.
- Salvatori, R., Plini, P., Giusto, M., Valt, M., Salzano, R., Montagnoli, M., Cagnati, A., Crepaz, G., & Sigismondi, D. (2011). Snow cover monitoring with images from digital camera systems. *Italian Journal of Remote Sensing*, 43(2), 137–145.
- Portenier, C., Hüsler, F., Härer, S., & Wunderle, S. (2020). Towards a webcam-based snow cover monitoring network: Methodology and evaluation. The Cryosphere, 14(4), 1409–1423. https://doi.org/10.5194/tc-14-1409-2020

