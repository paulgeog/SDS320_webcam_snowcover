# code written by Claude (Anthropic)

"""
snow_detection.py - algorithmic first-level snow masks for webcam images,
re-implemented from PRACTISE.m (Haerer et al., V.2.1).

    threshold_snow(filename)    blue-band histogram threshold (Salvatori et al. 2011)
    pca_snow(filename)          blue band + PCA for shaded snow (Haerer et al. 2016)
    pca_snow_zoned(filename)    pca_snow run separately on foreground and
                                background, merged into one result

    from src.snow_detection import threshold_snow, pca_snow, pca_snow_zoned
    res = pca_snow("7050-890711_20260101_1520UTC.jpg")
    res["mask"]        # bool H x W, True = snow

All return a dict with at least:
    mask       bool H x W, True = snow (excluded pixels = False)
    value      float H x W: 1 snow / 0 no snow / NaN excluded
               (PCA: also 0 < p < 1 for unsure pixels)
    valid      bool H x W, True = pixel used (not sky, not buildings)
    threshold  blue-band threshold that was used
               (pca_snow_zoned: dict per zone)

Default masks (white = masked object / zone), one of each kind per station in
data/fixed_masks/<Station>/*_<Station>_<kind>_mask_clean.png, kind =
    sky, perm_build                 (all functions)
    foreground, background          (pca_snow_zoned only)
"""
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from .config import STATIONS, FILENAME_RE, FIX_MASK_DIR, webcam_path


# ==========================================================================
# Shared helpers
# ==========================================================================
def _station(filename):
    """Station name derived from the webcam filename."""
    m = FILENAME_RE.match(Path(filename).name)
    if m is None or m["code"] not in STATIONS:
        raise ValueError(f"Cannot derive station from filename: {filename}")
    return STATIONS[m["code"]]


def _fixed_mask(station, kind):
    """The one clean mask of this kind (e.g. 'sky', 'perm_build') in data/fixed_masks/<Station>/."""
    hits = sorted((FIX_MASK_DIR / station).glob(f"*_{station}_{kind}_mask_clean.png"))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one {kind} mask in {FIX_MASK_DIR / station}, found {len(hits)}")
    return hits[0]


def _load_mask(path, is_white, shape, label):
    """Load a two-value mask PNG as bool (True = the masked object / zone)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    mask = np.asarray(Image.open(path).convert("L")) > 127
    if not is_white:
        mask = ~mask
    if mask.shape != shape:
        raise ValueError(f"{label} mask {mask.shape} and image {shape} differ in size")
    return mask


def load_image_and_mask(filename, sky_mask_path=None, sky_is_white=True,
                        buildings_mask_path=None, buildings_is_white=True):
    """Load the webcam image (path derived via config.webcam_path), the sky
    mask and the buildings mask. Returns (rgb uint8 HxWx3,
    valid bool HxW; True = not sky and not building).
    Default masks: data/fixed_masks/<Station>/*_<Station>_sky_mask_clean.png
                   data/fixed_masks/<Station>/*_<Station>_perm_build_mask_clean.png
    (is_white=True -> white = sky / building)."""
    filename = Path(filename).name
    station = _station(filename)

    img_path = webcam_path(filename)
    if not img_path.exists():
        raise FileNotFoundError(img_path)
    rgb = np.asarray(Image.open(img_path).convert("RGB"))
    shape = rgb.shape[:2]

    if sky_mask_path is None:
        sky_mask_path = _fixed_mask(station, "sky")
    valid = ~_load_mask(sky_mask_path, sky_is_white, shape, "Sky")

    if buildings_mask_path is None:
        buildings_mask_path = _fixed_mask(station, "perm_build")
    valid &= ~_load_mask(buildings_mask_path, buildings_is_white, shape, "Buildings")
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
def pca_classify(rgb, valid, min_value=127, window=5, thres_b_low=63, ps_cut=0.5,
                 shaded_margin=0.0, rock_ratio=1.0, flip_pc2=False, flip_pc3=False,
                 threshold=None):
    """Core of the PCA method on an image array: classifies the pixels where
    `valid` is True (threshold and PCA are computed from these pixels only).
    threshold: use this blue-band threshold instead of computing one.
    Returns the same dict as pca_snow."""
    px = rgb[valid].astype(np.int32)
    R, B = px[:, 0], px[:, 2]

    th = threshold if threshold is not None else blue_band_threshold(B, min_value, window)[0]
    isnow1 = B >= th                                        # sunlit snow

    S, V, var = pca_scores(px, flip_pc2, flip_pc3)
    shaded_cond = (S[:, 1] - S[:, 2] > shaded_margin) & (B >= thres_b_low)
    isnow2 = shaded_cond & (B < th)                         # shaded snow
    is_red = B < rock_ratio * R
    iunsure = ~(shaded_cond | isnow1) & ~is_red             # unsure (rest = rock)

    flat = np.zeros(len(B), dtype=float)
    flat[isnow1 | isnow2] = 1.0
    if iunsure.any():
        mini = max(B[iunsure].min() - 1, thres_b_low - 1)   # as PRACTISE.m
        flat[iunsure] = np.clip((B[iunsure] - mini) / (th - mini), 0, 1)

    value = np.full(valid.shape, np.nan)
    value[valid] = flat
    unsure = np.zeros(valid.shape, dtype=bool)
    unsure[valid] = iunsure & (flat > 0)

    cat = np.full(valid.shape, -1, dtype=np.int8)       # -1 = excluded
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


def pca_snow(filename, sky_mask_path=None, sky_is_white=True,
             buildings_mask_path=None, buildings_is_white=True,
             min_value=127, window=5, thres_b_low=63, ps_cut=0.5,
             shaded_margin=0.0, rock_ratio=1.0,
             flip_pc2=False, flip_pc3=False, threshold=None):
    """Haerer et al. (2016):
    1. sunlit snow : blue >= blue-band threshold
    2. shaded snow : PC2 - PC3 > shaded_margin and thres_b_low <= blue < threshold
    3. sunny rock  : of the rest, blue < rock_ratio * red
    4. the rest    : "unsure", linear snow probability from the blue band
    `mask` counts unsure pixels as snow if p >= ps_cut.
    Defaults (shaded_margin=0, rock_ratio=1) reproduce PRACTISE.m.
    shaded_margin=1 and ps_cut=1 reproduce threshold_snow.

    Extra keys: unsure (bool, decided only by the probability), loadings,
    explained_variance (PCA), category (int8: -1 excluded, 0 rock,
    1 sunlit, 2 shaded, 3 unsure), pc_diff (PC2 - PC3, NaN excluded)."""
    rgb, valid = load_image_and_mask(filename, sky_mask_path, sky_is_white,
                                     buildings_mask_path, buildings_is_white)
    return pca_classify(rgb, valid, min_value=min_value, window=window,
                       thres_b_low=thres_b_low, ps_cut=ps_cut,
                       shaded_margin=shaded_margin, rock_ratio=rock_ratio,
                       flip_pc2=flip_pc2, flip_pc3=flip_pc3, threshold=threshold)


# ==========================================================================
# Algorithm 3: PCA per zone (foreground / background)
# ==========================================================================
def pca_snow_zoned(filename, fg_params=None, bg_params=None, shared_threshold=False,
                   sky_mask_path=None, sky_is_white=True,
                   buildings_mask_path=None, buildings_is_white=True,
                   fg_mask_path=None, bg_mask_path=None, zones_are_white=True,
                   max_gap=0.01):
    """pca_snow run separately on the foreground and the background zone, with
    its own parameters, threshold and PCA per zone, merged into one result.

    fg_params, bg_params : dicts of pca_snow parameters (min_value, window,
        thres_b_low, ps_cut, shaded_margin, rock_ratio, flip_pc2, flip_pc3);
        missing keys use the pca_snow defaults.
        Threshold only for a zone: {"shaded_margin": 1, "ps_cut": 1}.
    shared_threshold : True -> one blue-band threshold from both zones together
        (min_value and window from fg_params), used in both zones.
    fg_mask_path, bg_mask_path : zone masks (white = zone if zones_are_white);
        default data/fixed_masks/<Station>/*_<Station>_foreground_mask_clean.png
        and ..._background_mask_clean.png
    max_gap : warn if more than this share of the valid pixels lies in neither
        zone. Gap pixels are excluded (NaN, like sky). Overlapping zones -> error.

    Returns the pca_snow keys merged over both zones, except:
        threshold, loadings, explained_variance : dicts per zone
        zone  : int8 H x W, -1 excluded, 0 foreground, 1 background
        valid : pixels in either zone (not sky, not buildings, not gap)"""
    fg_params, bg_params = dict(fg_params or {}), dict(bg_params or {})
    rgb, valid = load_image_and_mask(filename, sky_mask_path, sky_is_white,
                                     buildings_mask_path, buildings_is_white)
    shape = valid.shape
    station = _station(filename)
    if fg_mask_path is None:
        fg_mask_path = _fixed_mask(station, "foreground")
    if bg_mask_path is None:
        bg_mask_path = _fixed_mask(station, "background")
    fg = _load_mask(fg_mask_path, zones_are_white, shape, "Foreground") & valid
    bg = _load_mask(bg_mask_path, zones_are_white, shape, "Background") & valid

    overlap = fg & bg
    if overlap.any():
        raise ValueError(f"Foreground and background masks overlap in {overlap.sum()} pixels")
    gap = valid & ~fg & ~bg
    if gap.sum() > max_gap * valid.sum():
        warnings.warn(f"{gap.sum() / valid.sum():.1%} of the valid pixels are in neither zone "
                      f"and are excluded")

    if shared_threshold:
        th, _ = blue_band_threshold(rgb[..., 2][fg | bg],
                                    fg_params.get("min_value", 127), fg_params.get("window", 5))
        fg_params["threshold"] = bg_params["threshold"] = th

    value = np.full(shape, np.nan)
    unsure = np.zeros(shape, dtype=bool)
    category = np.full(shape, -1, dtype=np.int8)
    pc_diff = np.full(shape, np.nan)
    zone = np.full(shape, -1, dtype=np.int8)
    ps_cut = np.zeros(shape)
    thresholds, loadings, variances = {}, {}, {}

    for z, (name, zmask, params) in enumerate([("foreground", fg, fg_params),
                                               ("background", bg, bg_params)]):
        if not zmask.any():
            warnings.warn(f"{name} zone has no valid pixels; skipped")
            continue
        r = pca_classify(rgb, zmask, **params)
        value[zmask] = r["value"][zmask]
        unsure[zmask] = r["unsure"][zmask]
        category[zmask] = r["category"][zmask]
        pc_diff[zmask] = r["pc_diff"][zmask]
        zone[zmask] = z
        ps_cut[zmask] = params.get("ps_cut", 0.5)
        thresholds[name] = r["threshold"]
        loadings[name] = r["loadings"]
        variances[name] = r["explained_variance"]

    used = fg | bg
    mask = np.zeros(shape, dtype=bool)
    mask[used] = value[used] >= ps_cut[used]
    return {"mask": mask, "value": value, "valid": used, "unsure": unsure,
            "threshold": thresholds, "loadings": loadings,
            "explained_variance": variances, "category": category,
            "pc_diff": pc_diff, "zone": zone}
