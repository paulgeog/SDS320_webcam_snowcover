# SDS320 – Snow cover detection in webcam imagery

Course project for SDS320 Spatial Data Analytics (HS26, UZH).

The goal is to detect snow cover in georeferenced 360° webcam panoramas (Tschuggen station, 4260 × 800 px) with a semantic segmentation model and to map it onto the terrain. No labelled data existed at the start, so the labels were created semi-automatically first (threshold and PCA methods after PRACTISE V.2.1, then manual correction), and a U-Net was trained on them. The trained model is tested on held-out Tschuggen images and on a second camera (Prodkamm), and its predictions are projected onto the terrain as an interactive snow map.

## Contents
1. [Repository structure](#1-repository-structure)
2. [Setup](#2-setup)
3. [Workflow](#3-workflow)
4. [Conventions](#4-conventions)
5. [References](#5-references)

## 1. Repository structure

```
├── notebooks/
│   ├── 01_weather/           weather/daytime classifier and weather calendar
│   ├── 02_labels/            creating and correcting snow labels
│   ├── 03_segmentation/      data preparation, tiling, training and testing of the segmentation model
│   ├── 04_mapping/           from one webcam image to an interactive snow map
│   └── exploration/          side steps and earlier experiments, not part of the main pipeline
├── src/                      functions imported by the notebooks
│   ├── config.py             paths to local data (read from .env), stations and path helpers
│   ├── snow_detection.py     threshold and PCA snow classification (Python port of PRACTISE V.2.1)
│   ├── label_log.py          saving versioned label PNGs and logging them in logs/label_log.csv
│   ├── weather_classifier.py running the trained weather classifier
│   ├── evaluation.py         scoring and plotting of the segmentation model (used by 3-4a and 3-4b)
│   ├── predict.py            one image → class probabilities, snow probability and uncertainty
│   ├── snow_map.py           projecting a prediction onto the terrain, map tiles and the Leaflet map
│   └── visualise.py          plotting helpers for the labelling methods (comparison panels, swipe views)
├── data/                     local, not in git (see 2.1)
│   ├── fixed_masks/<Station>/   sky and permanent building masks, foreground/background zones, alignment.json
│   ├── surface/<Station>/       pixel → surface map of each camera, used for the snow map
│   └── outputs/                 weather classifier models, snow maps and other outputs
├── logs/
│   └── label_log.csv         one row per exported label: method, parameters, weather, score, notes
├── environment.yml           conda environment
├── .env.example              template for the local paths
└── To-Do.md                  open problems and ideas
```

Notebooks numbered `<stage>-<step>` form the main pipeline and are meant to be run in that order. Notebooks without a number are side steps (checks, visualisations, helpers).

## 2. Setup

### 2.1 Local data
Due to a licensing agreement, the Roundshot webcam images cannot be uploaded to GitHub. All images and everything derived from them (labels, training data, model outputs) are therefore stored locally, outside the repository. The paths to these folders are set in a `.env` file:

1. Copy `.env.example` to `.env` (in the repository root).
2. Fill in the three paths:
   - `WEBCAM_DIR`: raw webcam images, organised as `<Station>/MM/DD/<image>.jpg`
   - `LABEL_DIR`: label PNGs created in `02_labels`
   - `TRAIN_DIR`: training datasets (`dataset_v1`, `dataset_v2`, …) with their GeoTIFFs, tiles, models and predictions

`src/config.py` reads these paths and provides two helpers:
- `webcam_path(name)` returns the full path of a webcam image from its file name alone, e.g. `Image.open(webcam_path("7050-890711_20260225_1110UTC.jpg"))`
- `output_path(name)` returns a path in `data/outputs/<Station>/`, e.g. `mask.save(output_path("7050-890711_20260225_1110UTC_mask.png"))`

The `data/` folder in the repository is also excluded from git, as it contains image-derived files: the fixed masks in `data/fixed_masks/<Station>/` (with `alignment.json`, the shift that lines up images of other sizes with the masks), the camera's pixel → surface map in `data/surface/<Station>/`, and all outputs in `data/outputs/`.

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

The environment only lists the packages the code uses directly. The deep-learning stack (`geoai-py`, `torch`, `lightning`) is installed with pip and brings the rest it needs (`torchgeo`, `timm`, `segmentation-models-pytorch`, `scikit-learn`, …).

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

Label values: 0 = no snow, 1 = snow, 2 = clouds/fog, 255 = ignore (sky, permanent buildings).

### 3.3 Segmentation model (`notebooks/03_segmentation/`)
| Notebook | Purpose |
|---|---|
| `3-1_data_preparation` | Converts the labelled images and their labels into GeoTIFF pairs for GeoAI, wrap-padded at the panorama seam (4260 → 4544 px). |
| `3-2a_tiling_random` | Random 512 × 512 tiles with augmentation (flips, scaling, tilt, brightness/contrast/gamma) for the training set; the validation set on a regular grid as in `3-2b_tiling`. |
| `3-2b_tiling` | Alternative to `3-2a_tiling_random`: cuts the GeoTIFFs into 512 × 512 tiles on a regular grid. |
| `3-3_training` | Trains a U-Net (ResNet34 encoder, ImageNet weights) with `geoai.train_segmentation_model`. |
| `3-4a_testing` | Scores the trained model on the 9 held-out Tschuggen images (val and test, split by whole days). |
| `3-4b_testing_prodkamm` | Scores the same model on the labelled images of a second camera (Prodkamm), which it has never seen, to test how well it transfers to a new site. Results go to `TRAIN_DIR/prodkamm_test/`. |

Class values for training and prediction: 0 = ignore, 1 = no snow, 2 = snow, 3 = clouds/fog.

### 3.4 Snow map (`notebooks/04_mapping/`)
| Notebook | Purpose |
|---|---|
| `4-1_image_to_map` | The final pipeline: one webcam image in, one interactive snow map out. Predicts the image with a trained model, projects classes, snow probability and uncertainty onto the terrain with the camera's pixel → surface map, and writes `map.html` with its map tiles to `data/outputs/maps/<stem>_<dataset>_<run>/` (optionally also 1 m GeoTIFFs). Works with both naming schemes and image sizes (see 4), and with a fused day from `daily_fusion`. |

The map folder contains the webcam image and is not in git. `map.html` loads its tiles from the folders next to it, so keep the folder together.

### 3.5 Exploration and side steps (`notebooks/exploration/`)
| File | Purpose |
|---|---|
| `predict_single_image` | Predicts a single image with a trained model; the prediction can be saved as a label version and corrected in `2-2_label_editing`. |
| `predict_any_image` | Like `predict_single_image`, but for an image of any size and aspect ratio (other webcams, crops, the high-resolution Tschuggen images); compares several scales on the same image. |
| `daily_fusion` | Combines the predictions of all images of one day into one snow map, weighting the images by how well they saw the ground. The result can be mapped with `4-1_image_to_map`. |
| `sky_mask_extraction` | Extracts the sky mask from the camera's surface reference. |
| `labelling_exploration` | First tests of the threshold and PCA algorithms on single images. |
| `training_data` | Attempt to create labels with SAM2 (Segment Anything Model 2), which gave much worse results than the threshold/PCA approach. |
| `SAM2_code.md` | The script used inside the SAM2 repository to create the snow mask. |

## 4. Conventions
- **Imports:** every notebook first adds the repository root to `sys.path`, then imports from `src`, e.g. `from src.config import webcam_path`.
- **Image names:** webcam files are named `<camera code>_<YYYYMMDD>_<HHMM>UTC.jpg` (`7050-890711` = Tschuggen, `8898-3d15d8` = Prodkamm). Pasting the file name is enough, the path is derived via `webcam_path`. The newer high-resolution Tschuggen images are named `Tschuggen-<YYYY>_<MMDD>_<HHMMSS>.jpg` (10896 × 2048); `src/predict.py` resizes them to 4260 × 800 and shifts them by the alignment stored in `data/fixed_masks/<Station>/alignment.json`.
- **Panorama seam:** the 360° panoramas are wrap-padded by 284 columns (the first columns appended on the right) before tiling and prediction, so the model sees across the seam; predictions are cropped back to 4260 px.
- **Labels are never overwritten:** each export is a new version (`<stem>_label_vNN.png`) with its own row in `logs/label_log.csv`, including the git commit it was made with.

## 5. References
- Härer, S., Bernhardt, M., & Schulz, K. (2016). PRACTISE – Photo Rectification And ClassificaTIon SoftwarE (V.2.1). *Geoscientific Model Development*, 9, 307–321.
- Salvatori, R., Plini, P., Giusto, M., Valt, M., Salzano, R., Montagnoli, M., Cagnati, A., Crepaz, G., & Sigismondi, D. (2011). Snow cover monitoring with images from digital camera systems. *Italian Journal of Remote Sensing*, 43(2), 137–145.
- Portenier, C., Hüsler, F., Härer, S., & Wunderle, S. (2020). Towards a webcam-based snow cover monitoring network: Methodology and evaluation. *The Cryosphere*, 14(4), 1409–1423. https://doi.org/10.5194/tc-14-1409-2020
