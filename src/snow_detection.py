"""
snow_detection.py - algorithmic first-level snow masks for webcam images,
re-implemented from PRACTISE.m (Haerer et al., V.2.1).

    threshold_snow(filename)  blue-band histogram threshold (Salvatori et al. 2011)
    pca_snow(filename)        blue band + PCA for shaded snow (Haerer et al. 2016)

    from src.snow_detection import threshold_snow, pca_snow
    res = pca_snow("7050-890711_20260101_1520UTC.jpg")
    res["mask"]        # bool H x W, True = snow

Both return a dict with at least:
    mask       bool H x W, True = snow (sky/buildings = False)
    value      float H x W: 1 snow / 0 no snow / NaN sky or buildings
               (pca_snow: also 0 < p < 1 for unsure pixels)
    valid      bool H x W, True = pixel used (not sky, not buildings)
    threshold  blue-band threshold that was used
"""
from pathlib import Path

import numpy as np
from PIL import Image

from .config import ROOT, STATIONS, FILENAME_RE, FIX_MASK_DIR, webcam_path


# ==========================================================================
# Shared helpers
# ==========================================================================
def _fixed_mask(station, kind):
    """The one clean mask of this kind (e.g. 'sky', 'perm_build') in data/fixed_masks/<Station>/."""
    hits = sorted((FIX_MASK_DIR / station).glob(f"*_{station}_{kind}_mask_clean.png"))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one {kind} mask in {FIX_MASK_DIR / station}, found {len(hits)}")
    return hits[0]

def load_image_and_mask(filename, sky_mask_path=None, sky_is_white=True,
                        buildings_mask_path=None, buildings_is_white=True):
    """Load the webcam image (path derived via config.webcam_path), the sky
    mask and optionally a buildings mask. Returns (rgb uint8 HxWx3,
    valid bool HxW; True = not sky and not building).
    Default sky mask: data/fixed_masks/<Station>/*_<Station>_sky_mask_clean.png
    Buildings mask: only used if buildings_mask_path is given
    (buildings_is_white=True -> white = building)."""
    filename = Path(filename).name
    m = FILENAME_RE.match(filename)
    if m is None or m["code"] not in STATIONS:
        raise ValueError(f"Cannot derive station from filename: {filename}")
    station = STATIONS[m["code"]]

    img_path = webcam_path(filename)
    if not img_path.exists():
        raise FileNotFoundError(img_path)
    rgb = np.asarray(Image.open(img_path).convert("RGB"))

    if sky_mask_path is None:
        sky_mask_path = _fixed_mask(station, "sky")
    sky = np.asarray(Image.open(sky_mask_path).convert("L")) > 127
    valid = ~sky if sky_is_white else sky.copy()
    if valid.shape != rgb.shape[:2]:
        raise ValueError(f"Sky mask {valid.shape} and image {rgb.shape[:2]} differ in size")

    if buildings_mask_path is None:
        buildings_mask_path = _fixed_mask(station, "perm_build")
    elif not Path(buildings_mask_path).exists():
        raise FileNotFoundError(buildings_mask_path)
    buildings_mask_path = Path(buildings_mask_path)
    if buildings_mask_path.exists():
        bld = np.asarray(Image.open(buildings_mask_path).convert("L")) > 127
        if not buildings_is_white:
            bld = ~bld
        if bld.shape != valid.shape:
            raise ValueError(f"Buildings mask {bld.shape} and image {valid.shape} differ in size")
        valid &= ~bld
    return rgb, valid


def _moving_average(hist, window):
    """Centred moving average; edge bins are NaN (as in PRACTISE.m)."""
    if window % 2 == 0:                      # PRACTISE.m makes even windows odd
        window += 1
    out = np.full(hist.shape, np.nan)
    k = window // 2
    out[k:len(hist) - k] = np.convolve(hist.astype(float),
                                       np.ones(window) / window, mode="valid")
    return out


def blue_band_threshold(blue, min_value=127, window=5):
    """Slope logic of PRACTISE.m: first negative slope from DN `min_value`,
    then the first positive slope after it -> that bin is the local minimum.
    No minimum found -> `min_value`. Returns (threshold, smoothed histogram)."""
    hist = np.bincount(blue.astype(np.int64), minlength=256)[:256]
    mean = _moving_average(hist, window)
    d = np.append(np.diff(mean), np.nan)     # d[k] = mean[k+1] - mean[k]
    max_blue = int(blue.max())

    lo = min_value - 1
    neg = np.flatnonzero(d[lo:max_blue] < 0)
    if neg.size == 0:
        return min_value, mean
    i = lo + neg[0]
    pos = np.flatnonzero(d[i:max_blue] > 0)
    if pos.size == 0:
        return min_value, mean
    return int(i + pos[0]), mean


def pca_scores(px, flip_pc2=False, flip_pc3=False):
    """PCA on standardised RGB (m x 3) with ONE global min-max scaling, as in
    PRACTISE.m. PRACTISE.m has no sign convention (signs come from LAPACK), so
    here: PC1 positive loadings, PC2 blue loading > red loading, PC3 positive
    green loading (arbitrary -> check, use flip_pc3).
    Returns (scores m x 3 in [0,1], loadings 3x3 [rows R,G,B], variance ratios)."""
    Z = px.astype(np.float64)
    Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0, ddof=1) + 1e-12)
    eigval, V = np.linalg.eigh(Z.T @ Z)
    order = np.argsort(eigval)[::-1]
    eigval, V = eigval[order], V[:, order]

    if V[:, 0].sum() < 0:
        V[:, 0] *= -1
    if V[2, 1] - V[0, 1] < 0:
        V[:, 1] *= -1
    if V[1, 2] < 0:
        V[:, 2] *= -1
    if flip_pc2:
        V[:, 1] *= -1
    if flip_pc3:
        V[:, 2] *= -1

    S = Z @ V
    S = (S - S.min()) / (S.max() - S.min())
    return S, V, eigval / eigval.sum()


# ==========================================================================
# Algorithm 1: blue-band threshold
# ==========================================================================
def threshold_snow(filename, sky_mask_path=None, sky_is_white=True,
                   buildings_mask_path=None, buildings_is_white=True,
                   min_value=127, window=5):
    """Salvatori et al. (2011): blue >= first local minimum of the smoothed
    blue-band histogram (from DN 127 on, else 127) -> snow.

    Extra key: hist_smoothed (256-bin smoothed blue histogram)."""
    rgb, valid = load_image_and_mask(filename, sky_mask_path, sky_is_white,
                                     buildings_mask_path, buildings_is_white)
    blue = rgb[..., 2][valid]
    th, hist_mean = blue_band_threshold(blue, min_value, window)

    value = np.full(valid.shape, np.nan)
    value[valid] = (blue >= th).astype(float)
    return {"mask": value == 1, "value": value, "valid": valid,
            "threshold": th, "hist_smoothed": hist_mean}


# ==========================================================================
# Algorithm 2: blue band + PCA
# ==========================================================================
def pca_snow(filename, sky_mask_path=None, sky_is_white=True,
             buildings_mask_path=None, buildings_is_white=True,
             min_value=127, window=5, thres_b_low=63, ps_cut=0.5,
             shaded_margin=0.0, rock_ratio=1.0,
             flip_pc2=False, flip_pc3=False):
    """Haerer et al. (2016):
    1. sunlit snow : blue >= blue-band threshold
    2. shaded snow : PC2 - PC3 > shaded_margin and thres_b_low <= blue < threshold
    3. sunny rock  : of the rest, blue < rock_ratio * red
    4. the rest    : "unsure", linear snow probability from the blue band
    `mask` counts unsure pixels as snow if p >= ps_cut.
    Defaults (shaded_margin=0, rock_ratio=1) reproduce PRACTISE.m.

    Extra keys: unsure (bool, decided only by the probability), loadings,
    explained_variance (PCA)."""
    rgb, valid = load_image_and_mask(filename, sky_mask_path, sky_is_white,
                                     buildings_mask_path, buildings_is_white)
    px = rgb[valid].astype(np.int32)
    R, B = px[:, 0], px[:, 2]

    th, _ = blue_band_threshold(B, min_value, window)
    isnow1 = B >= th                                        # sunlit snow

    S, V, var = pca_scores(px, flip_pc2, flip_pc3)
    shaded_cond = (S[:, 1] - S[:, 2] > shaded_margin) & (B >= thres_b_low)
    isnow2 = shaded_cond & (B < th)                         # shaded snow
    is_red = B < rock_ratio * R
    irock = ~(shaded_cond | isnow1) & is_red                # sunny rock
    iunsure = ~(shaded_cond | isnow1) & ~is_red             # unsure

    flat = np.zeros(len(B), dtype=float)
    flat[isnow1 | isnow2] = 1.0
    if iunsure.any():
        mini = max(B[iunsure].min() - 1, thres_b_low - 1)   # as PRACTISE.m
        flat[iunsure] = np.clip((B[iunsure] - mini) / (th - mini), 0, 1)

    value = np.full(valid.shape, np.nan)
    value[valid] = flat
    unsure = np.zeros(valid.shape, dtype=bool)
    unsure[valid] = iunsure & (flat > 0)
    
    cat = np.full(valid.shape, -1, dtype=np.int8)       # -1 = masked (sky, buildings)
    flat_cat = np.zeros(len(B), dtype=np.int8)          # 0 = rock
    flat_cat[isnow1] = 1                                # 1 = sunlit snow
    flat_cat[isnow2] = 2                                # 2 = shaded snow
    flat_cat[iunsure] = 3                               # 3 = unsure
    cat[valid] = flat_cat

    pc_diff = np.full(valid.shape, np.nan)
    pc_diff[valid] = S[:, 1] - S[:, 2]

    return {"mask": np.nan_to_num(value, nan=0.0) >= ps_cut,
            "value": value,
            "valid": valid,
            "unsure": unsure,
            "threshold": th,
            "loadings": V,
            "explained_variance": var,
            "category": cat,
            "pc_diff": pc_diff}