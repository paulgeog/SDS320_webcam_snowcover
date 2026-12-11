# code written by Claude (Anthropic)

"""
snow_map.py - snow cover map from a segmentation prediction and the camera's
pixel -> surface map (see SURFACE.md / data/surface/<Station>/<cam>/).

The geometry (which map cell is seen by which image pixel) depends only on the
surface map and the settings, not on the image. It is computed once and cached;
each image is then mapped with a single array lookup.

    from src.snow_map import (load_surface, load_geometry, load_prediction,
                              building_mask, map_image, write_tiles, building_tiles,
                              interactive_map)

    surf = load_surface(SURFACE)
    geom = load_geometry(surf, max_range=5000, min_grazing_deg=5,
                         buildings=building_mask(IMG))              # cached
    pred = load_prediction(IMG, DATASET, RUN_NAME)
    mapped = map_image(geom, pred)                 # grid at the tile zoom + 10 m counts
    write_tiles(mapped["grid"], geom, out_dir / "tiles_classes", layer="classes")
    building_tiles(geom)                           # fixed buildings layer, once per geometry

Class values on the map: 0 not observed, 1 no snow, 2 snow, 3 cloud/fog.
Continuous layers (snow probability, uncertainty; see src/predict.py) are mapped the same way:
encode_unit stores [0, 1] as 1..255 (0 = no value), map_layer puts them on the tile grid and
write_tiles(layer="snow_prob" / "uncertainty") draws them with the colour ramps in RAMPS.
Buildings are a separate, fixed map layer (value 4 in the GeoTIFF): the permanent buildings
mask projected onto the map, independent of the image.

Geometry, in short
------------------
- Pixel corners are the mean of the 4 neighbouring pixel centres (360° wrap left/right).
- A corner is invalid if a neighbour has no coordinates (sky, nearer than 10 m) or if
  the neighbours' distances differ by more than 1 + pixel angle / tan(min grazing angle):
  a ridge with terrain behind it and a slope seen flatter than that look the same.
- Footprints (4 valid corners, longer diagonal <= burn_max_footprint) are burned from
  far to near, so where they overlap the nearer pixel wins.
- Building pixels (permanent buildings mask) get their own footprints: their corners are
  the mean of the neighbouring *building* pixels only, without the edge test, so flat roofs
  and facades seen at a shallow angle are kept and the footprint does not stretch onto the
  terrain behind. They are burned last, on top of the terrain: in the lookup they occlude
  the terrain behind them (their class in the prediction is 0, so "not observed"), and on
  their own they form the map-space buildings mask (build_merc_cell, build_lv95_cell).
- Two lookups are stored as sparse (cell, pixel) pairs: one on the Web Mercator pixel
  grid of the highest tile zoom (aligned to the XYZ tiles, so no reprojection per image),
  one on an LV95 grid of res_fine metres (GeoTIFF export, 10 m aggregation).
"""
import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .config import TRAIN_DIR, STATIONS, FILENAME_RE

ORIG_WIDTH = 4260                       # panorama width without wrap padding
CLASS_NAMES = {0: "not observed", 1: "no snow", 2: "snow", 3: "cloud/fog", 4: "building"}
CLASS_COLOURS = {1: (139, 69, 19), 2: (0, 255, 255), 3: (255, 255, 0), 4: (255, 0, 255)}
NOT_OBSERVED_COLOUR = (128, 128, 128)

# Web Mercator (EPSG:3857)
_R = 6378137.0
_ORIGIN = np.pi * _R                    # 20037508.34 m: x of the left / y of the top tile edge
_TILE = 256

GEOMETRY_VERSION = 3                    # bump when the geometry code changes -> new cache


# ==========================================================================
# Inputs
# ==========================================================================
def load_surface(surface_path):
    """Pixel -> surface map as a dict of arrays (loaded once, not lazily) plus its metadata."""
    surface_path = Path(surface_path)
    with np.load(surface_path) as z:
        surf = {k: z[k] for k in z.files}
    meta = json.loads(surface_path.with_suffix(".json").read_text())
    surf["meta"] = meta
    surf["path"] = surface_path
    surf["cam_e"], surf["cam_n"] = meta["pose"]["cam_e"], meta["pose"]["cam_n"]
    return surf


def load_prediction(img_name, dataset, run_name):
    """Class map (0 ignore, 1 no snow, 2 snow, 3 cloud/fog) of img_name from a training run.

    Looks in TRAIN_DIR/<dataset>/models/<run>/predictions/{val,test,single}/<stem>.tif.
    Warns if the image was used to train the dataset."""
    import rasterio

    run_dir = TRAIN_DIR / dataset / "models" / run_name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"{run_dir} not found")
    stem = Path(img_name).stem
    hits = sorted((run_dir / "predictions").rglob(f"{stem}.tif"))
    if not hits:
        raise FileNotFoundError(
            f"No prediction of {run_name} for {img_name}. "
            "Run predict_single_image (or 3-4a_testing for val/test images) first.")
    with rasterio.open(hits[0]) as src:
        pred = src.read(1)[:, :ORIG_WIDTH]          # remove the wrap padding
    print(f"loaded predictions/{hits[0].parent.name}/{hits[0].name}")
    if any((TRAIN_DIR / dataset / "geotiff" / "train").rglob(f"{stem}*")):
        warnings.warn(f"{img_name} was used for training {dataset}. "
                      "This map shows training data, not an independent result.")
    return pred


def building_mask(img_name=None, shape=(800, ORIG_WIDTH), station=None):
    """Permanent buildings mask of the image's station (True = building).
    Give station directly for file names without the webcam code (e.g. Tschuggen-2026_1205_154000.jpg)."""
    from .snow_detection import _fixed_mask, _load_mask
    if station is None:
        station = STATIONS[FILENAME_RE.match(Path(img_name).name)["code"]]
    return _load_mask(_fixed_mask(station, "perm_build"), True, shape, "perm_build")





# ==========================================================================
# Geometry
# ==========================================================================
def _corner_stack(a):
    """The 4 neighbouring pixel values around each pixel corner, shape (4, H+1, W+1)."""
    p = np.pad(a, ((1, 1), (0, 0)), constant_values=np.nan)
    p = np.concatenate([p[:, -1:], p, p[:, :1]], axis=1)          # 360° wrap
    return np.stack([p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]])


def footprint_corners(surf, max_range, min_grazing_deg):
    """Pixel corners in LV95, the edge test, and which pixels get a footprint.

    Returns dict: E_c, N_c (H+1, W+1; NaN = invalid corner), fp (H, W bool),
    size (H, W, longer footprint diagonal in m), jump_ratio, pix_rad."""
    rng = surf["range_m"]
    pix_rad = np.deg2rad(max(np.nanmedian(np.abs(np.diff(surf["elevation_deg"], axis=0))),
                             np.nanmedian(np.abs(np.diff(surf["azimuth_deg"])))))
    jump_ratio = 1 + pix_rad / np.tan(np.deg2rad(min_grazing_deg))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # all-NaN corners (sky)
        E_c = np.nanmean(_corner_stack(surf["lv95_e"].astype(np.float64)), axis=0)
        N_c = np.nanmean(_corner_stack(surf["lv95_n"].astype(np.float64)), axis=0)
        r = _corner_stack(rng.astype(np.float64))
        jump = (np.nanmax(r, axis=0) / np.nanmin(r, axis=0) > jump_ratio) | np.isnan(r).any(axis=0)
    E_c[jump] = np.nan
    N_c[jump] = np.nan

    ok = np.isfinite(E_c)
    used = surf["valid_mask"] & (rng <= max_range)
    fp = used & ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        size = np.fmax(np.hypot(E_c[:-1, :-1] - E_c[1:, 1:], N_c[:-1, :-1] - N_c[1:, 1:]),
                       np.hypot(E_c[:-1, 1:] - E_c[1:, :-1], N_c[:-1, 1:] - N_c[1:, :-1]))
    return {"E_c": E_c, "N_c": N_c, "fp": fp, "size": size, "used": used,
            "jump_ratio": jump_ratio, "pix_rad": pix_rad}


def _rings(X, Y, rows, cols):
    """Closed rings (TL, TR, BR, BL, TL) of the footprints, shape (n, 5, 2)."""
    xs = np.stack([X[rows, cols], X[rows, cols + 1], X[rows + 1, cols + 1], X[rows + 1, cols], X[rows, cols]], 1)
    ys = np.stack([Y[rows, cols], Y[rows, cols + 1], Y[rows + 1, cols + 1], Y[rows + 1, cols], Y[rows, cols]], 1)
    return np.stack([xs, ys], axis=-1)


def _burn(rings, values, transform, shape):
    """Burn polygons (in order, later ones win) into a uint32 raster; returns sparse (cell, value)."""
    import shapely
    from rasterio import features

    polys = shapely.polygons(rings)
    raster = features.rasterize(zip(polys, values.tolist()), out_shape=shape, transform=transform,
                                fill=0, dtype="uint32")
    cell = np.flatnonzero(raster).astype(np.uint32)
    val = raster.ravel()[cell]
    del raster
    return cell, val


def _tile_range(x_min, x_max, y_min, y_max, z):
    """XYZ tile index range covering a Web Mercator bounding box at zoom z."""
    tile_m = 2 * _ORIGIN / 2 ** z
    tx0, tx1 = int((x_min + _ORIGIN) // tile_m), int((x_max + _ORIGIN) // tile_m)
    ty0, ty1 = int((_ORIGIN - y_max) // tile_m), int((_ORIGIN - y_min) // tile_m)
    return tx0, tx1, ty0, ty1


def _cache_name(surf, settings):
    key = json.dumps({"surface": surf["meta"].get("reference", {}).get("sha16", surf["path"].name),
                      "v": GEOMETRY_VERSION, **settings}, sort_keys=True)
    h = hashlib.sha1(key.encode()).hexdigest()[:10]
    return f"{surf['path'].name.split('.surface')[0]}_geometry_{h}"


def load_geometry(surf, max_range=5000, min_grazing_deg=5, burn_max_footprint=300,
                  res_fine=1, res_coarse=10, tile_zoom=(13, 17), lookup_zoom=15,
                  buildings=None, cache_dir=None, rebuild=False):
    """Geometry lookups for this surface map and settings, from the cache or built (once).

    Returns a dict with
      merc_cell, merc_pix   sparse lookup on the Web Mercator grid at zoom tile_zoom[1]
      merc_shape, merc_tx0, merc_ty0, merc_res, merc_x0, merc_y0
      lv95_cell, lv95_pix   sparse lookup on the LV95 grid at res_fine
      lv95_shape, lv95_e0, lv95_n1, res_fine
      agg_cell, agg_pix, agg_w   (coarse cell, pixel, number of fine cells) for res_coarse
      agg_shape, res_coarse
      panel_png             PNG bytes of the map -> pixel lookup at lookup_zoom (webcam panel)
    buildings: permanent buildings mask (H, W bool) or None; building pixels get footprints
    from building neighbours only and are burned on top (see module docstring), and
      build_merc_cell, build_lv95_cell   the map cells covered by buildings
    are added.
    Pixel indices are row * width + col."""
    settings = dict(max_range=float(max_range), min_grazing_deg=float(min_grazing_deg),
                    burn_max_footprint=float(burn_max_footprint), res_fine=float(res_fine),
                    res_coarse=float(res_coarse), tile_zmax=int(tile_zoom[1]), lookup_zoom=int(lookup_zoom),
                    buildings=None if buildings is None else
                    hashlib.sha1(np.packbits(np.asarray(buildings, bool)).tobytes()).hexdigest()[:10])
    if res_coarse % res_fine:
        raise ValueError("res_coarse must be a multiple of res_fine")
    cache_dir = Path(cache_dir) if cache_dir else surf["path"].parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = _cache_name(surf, settings)
    npz, png = cache_dir / f"{name}.npz", cache_dir / f"{name}_panel.png"

    if npz.exists() and png.exists() and not rebuild:
        with np.load(npz) as z:
            geom = {k: z[k] for k in z.files}
        geom = {k: (v.item() if v.ndim == 0 else v) for k, v in geom.items()}
        geom["merc_shape"] = tuple(int(s) for s in geom["merc_shape"])
        geom["lv95_shape"] = tuple(int(s) for s in geom["lv95_shape"])
        geom["agg_shape"] = tuple(int(s) for s in geom["agg_shape"])
        geom["img_shape"] = tuple(int(s) for s in geom["img_shape"])
        geom["panel_png"] = png.read_bytes()
        geom["settings"] = settings
        geom["cache_stem"] = cache_dir / name
        geom["tile_zmin"] = int(tile_zoom[0])
        print(f"geometry from cache: {npz.name}")
        return geom

    print("building geometry (once for these settings) ...")
    geom = _build_geometry(surf, building_px=buildings, **settings)
    np.savez(npz, **{k: v for k, v in geom.items() if k not in ("panel_png", "settings")})
    for d in cache_dir.glob(f"{name}_tiles_buildings*"):                      # stale tiles
        shutil.rmtree(d, ignore_errors=True)
    png.write_bytes(geom["panel_png"])
    (cache_dir / f"{name}.json").write_text(json.dumps(settings, indent=2))
    for k in ("merc_shape", "lv95_shape", "agg_shape", "img_shape"):
        geom[k] = tuple(int(v) for v in geom[k])
    geom["settings"] = settings
    geom["cache_stem"] = cache_dir / name
    geom["tile_zmin"] = int(tile_zoom[0])
    print(f"saved {npz.name}")
    return geom


def _building_corners(surf, building_px):
    """Corners from building neighbours only (no edge test). NaN where no building neighbour."""
    nb = _corner_stack(np.where(building_px, 1.0, np.nan))       # NaN = neighbour is not a building
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        E_b = np.nanmean(_corner_stack(surf["lv95_e"].astype(np.float64)) * nb, axis=0)
        N_b = np.nanmean(_corner_stack(surf["lv95_n"].astype(np.float64)) * nb, axis=0)
    return E_b, N_b


def _build_geometry(surf, max_range, min_grazing_deg, burn_max_footprint,
                    res_fine, res_coarse, tile_zmax, lookup_zoom, buildings=None, building_px=None):
    from pyproj import Transformer
    from rasterio.transform import from_origin

    H, W = surf["range_m"].shape
    fc = footprint_corners(surf, max_range, min_grazing_deg)
    burn = fc["fp"] & (fc["size"] <= burn_max_footprint)
    E_c, N_c = fc["E_c"], fc["N_c"]

    def far_to_near(mask):
        r, c = np.where(mask)
        o = np.argsort(-surf["range_m"][r, c], kind="stable")      # far first: nearer pixels win
        return r[o], c[o]

    # terrain footprints, then building footprints on top
    parts = []                                                       # (corner E, corner N, rows, cols)
    if building_px is not None:
        bpx = np.asarray(building_px, bool) & fc["used"]
        burn &= ~bpx
        E_b, N_b = _building_corners(surf, bpx)
        okb = np.isfinite(E_b)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            size_b = np.fmax(np.hypot(E_b[:-1, :-1] - E_b[1:, 1:], N_b[:-1, :-1] - N_b[1:, 1:]),
                             np.hypot(E_b[:-1, 1:] - E_b[1:, :-1], N_b[:-1, 1:] - N_b[1:, :-1]))
        burn_b = bpx & okb[:-1, :-1] & okb[:-1, 1:] & okb[1:, :-1] & okb[1:, 1:] & (size_b <= burn_max_footprint)
        parts = [(E_c, N_c, *far_to_near(burn)), (E_b, N_b, *far_to_near(burn_b))]
        n_build = int(burn_b.sum())
        print(f"  building pixels: {bpx.sum():,}, with footprint {burn_b.sum():,}")
    else:
        parts = [(E_c, N_c, *far_to_near(burn))]
        n_build = 0

    rows = np.concatenate([p[2] for p in parts])
    cols = np.concatenate([p[3] for p in parts])
    pix = (rows.astype(np.int64) * W + cols).astype(np.uint32)
    print(f"  {len(rows):,} footprints ({len(rows) / fc['used'].sum():.1%} of the used pixels), "
          f"jump ratio {fc['jump_ratio']:.4f}")

    def all_rings(X_list, Y_list):
        return np.concatenate([_rings(X, Y, r, c) for X, Y, (_, _, r, c) in zip(X_list, Y_list, parts)])

    # ---- LV95 grid at res_fine, aligned to res_coarse
    rings = all_rings([p[0] for p in parts], [p[1] for p in parts])
    e_min, e_max = np.nanmin(rings[..., 0]), np.nanmax(rings[..., 0])
    n_min, n_max = np.nanmin(rings[..., 1]), np.nanmax(rings[..., 1])
    e0 = np.floor(e_min / res_coarse) * res_coarse
    n1 = np.ceil(n_max / res_coarse) * res_coarse
    ncol_c = int(np.ceil((e_max - e0) / res_coarse))
    nrow_c = int(np.ceil((n1 - n_min) / res_coarse))
    f = int(round(res_coarse / res_fine))
    lv_shape = (nrow_c * f, ncol_c * f)
    print(f"  LV95 grid {lv_shape[0]} × {lv_shape[1]} at {res_fine:g} m")
    lv_cell, lv_val = _burn(rings, pix + 1, from_origin(e0, n1, res_fine, res_fine), lv_shape)
    lv_pix = lv_val - 1
    b_lv = _burn(rings[len(rings) - n_build:], np.ones(n_build, np.uint32),
                 from_origin(e0, n1, res_fine, res_fine), lv_shape)[0] if n_build else np.zeros(0, np.uint32)
    del rings, lv_val

    # coarse aggregation: (coarse cell, pixel) -> number of fine cells
    r_f, c_f = np.divmod(lv_cell.astype(np.int64), lv_shape[1])
    agg_key = ((r_f // f) * ncol_c + c_f // f) * (H * W) + lv_pix
    keys, counts = np.unique(agg_key, return_counts=True)
    agg_cell, agg_pix = np.divmod(keys, H * W)
    del r_f, c_f, agg_key, keys

    # ---- Web Mercator grid at the highest tile zoom
    zmax = tile_zmax
    to_merc = Transformer.from_crs("EPSG:2056", "EPSG:3857", always_xy=True)
    X_list, Y_list = [], []
    for E_, N_, _, _ in parts:
        X_, Y_ = np.full_like(E_, np.nan), np.full_like(N_, np.nan)
        ok_ = np.isfinite(E_)
        X_[ok_], Y_[ok_] = to_merc.transform(E_[ok_], N_[ok_])
        X_list.append(X_); Y_list.append(Y_)
    rings = all_rings(X_list, Y_list)
    tx0, tx1, ty0, ty1 = _tile_range(np.nanmin(rings[..., 0]), np.nanmax(rings[..., 0]),
                                     np.nanmin(rings[..., 1]), np.nanmax(rings[..., 1]), zmax)
    res_m = 2 * _ORIGIN / 2 ** zmax / _TILE
    x0, y0 = -_ORIGIN + tx0 * _TILE * res_m, _ORIGIN - ty0 * _TILE * res_m
    m_shape = ((ty1 - ty0 + 1) * _TILE, (tx1 - tx0 + 1) * _TILE)
    print(f"  Web Mercator grid {m_shape[0]} × {m_shape[1]} at zoom {zmax}")
    m_cell, m_val = _burn(rings, pix + 1, from_origin(x0, y0, res_m, res_m), m_shape)
    m_pix = m_val - 1
    b_m = _burn(rings[len(rings) - n_build:], np.ones(n_build, np.uint32),
                from_origin(x0, y0, res_m, res_m), m_shape)[0] if n_build else np.zeros(0, np.uint32)
    del rings, m_val

    # ---- webcam panel lookup: the zoom-zmax lookup sampled at lookup_zoom, RGB = pixel index + 1
    s = 2 ** (zmax - lookup_zoom)
    r_m, c_m = np.divmod(m_cell.astype(np.int64), m_shape[1])
    keep = (r_m % s == s // 2) & (c_m % s == s // 2)
    p_shape = (-(-m_shape[0] // s), -(-m_shape[1] // s))
    lk = np.zeros(p_shape, np.uint32)
    lk[r_m[keep] // s, c_m[keep] // s] = m_pix[keep] + 1
    rgb = np.stack([(lk >> 16) & 255, (lk >> 8) & 255, lk & 255], axis=-1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    del r_m, c_m, keep, lk, rgb

    return dict(
        merc_cell=m_cell, merc_pix=m_pix.astype(np.uint32), merc_shape=np.array(m_shape),
        merc_tx0=tx0, merc_ty0=ty0, merc_res=res_m, merc_x0=x0, merc_y0=y0,
        tile_zmax=zmax, lookup_zoom=lookup_zoom,
        lv95_cell=lv_cell, lv95_pix=lv_pix.astype(np.uint32), lv95_shape=np.array(lv_shape),
        lv95_e0=e0, lv95_n1=n1, res_fine=res_fine,
        agg_cell=agg_cell.astype(np.uint32), agg_pix=agg_pix.astype(np.uint32),
        agg_w=counts.astype(np.uint32), agg_shape=np.array((nrow_c, ncol_c)), res_coarse=res_coarse,
        img_shape=np.array((H, W)), cam_e=surf["cam_e"], cam_n=surf["cam_n"],
        jump_ratio=fc["jump_ratio"], n_footprints=len(rows),
        build_merc_cell=b_m, build_lv95_cell=b_lv,
        panel_png=buf.getvalue(),
    )


# ==========================================================================
# Per image
# ==========================================================================
def map_image(geom, cls):
    """Map one image's classes (H, W uint8) with the cached geometry.

    Returns dict:
      grid      uint8 class raster on the Web Mercator grid (tiles)
      counts    (5, rows, cols) area in fine cells per class on the coarse LV95 grid
      snow_frac snow / (snow + no snow) per coarse cell, NaN where no ground was seen"""
    flat = cls.ravel()
    grid = np.zeros(geom["merc_shape"], np.uint8)
    grid.ravel()[geom["merc_cell"]] = flat[geom["merc_pix"]]

    n_coarse = int(np.prod(geom["agg_shape"]))
    c_agg = flat[geom["agg_pix"]]
    counts = np.stack([np.bincount(geom["agg_cell"], weights=geom["agg_w"] * (c_agg == k), minlength=n_coarse)
                       for k in range(5)]).reshape(5, *geom["agg_shape"])
    seen = counts[1] + counts[2]
    with np.errstate(invalid="ignore", divide="ignore"):
        snow_frac = np.where(seen > 0, counts[2] / seen, np.nan)
    return {"grid": grid, "counts": counts, "snow_frac": snow_frac}


def map_layer(geom, values):
    """Any per-pixel uint8 layer (H, W) on the Web Mercator grid of the tiles (0 where not seen),
    e.g. encode_unit(snow probability)."""
    grid = np.zeros(geom["merc_shape"], np.uint8)
    grid.ravel()[geom["merc_cell"]] = values.ravel()[geom["merc_pix"]]
    return grid


def lv95_raster(geom, cls, buildings=True):
    """Class raster on the LV95 fine grid (for the GeoTIFF export); buildings as value 4."""
    out = np.zeros(geom["lv95_shape"], np.uint8)
    out.ravel()[geom["lv95_cell"]] = cls.ravel()[geom["lv95_pix"]]
    if buildings and "build_lv95_cell" in geom:
        out.ravel()[geom["build_lv95_cell"]] = 4
    return out


def save_geotiff(path, raster, geom):
    """Single-band class GeoTIFF in LV95 with a colour table (0 = transparent), sparse and tiled."""
    import rasterio
    from rasterio.transform import from_origin

    with rasterio.open(path, "w", driver="GTiff", height=raster.shape[0], width=raster.shape[1],
                       count=1, dtype="uint8", crs="EPSG:2056", nodata=0,
                       transform=from_origin(geom["lv95_e0"], geom["lv95_n1"], geom["res_fine"], geom["res_fine"]),
                       compress="deflate", tiled=True, sparse_ok=True) as dst:
        dst.write(raster, 1)
        dst.write_colormap(1, {0: (0, 0, 0, 0), **{k: (*c, 255) for k, c in CLASS_COLOURS.items()}})


def lv95_layer(geom, values):
    """Any per-pixel uint8 layer (H, W) on the LV95 fine grid, 0 where no pixel sees the cell."""
    out = np.zeros(geom["lv95_shape"], np.uint8)
    out.ravel()[geom["lv95_cell"]] = values.ravel()[geom["lv95_pix"]]
    return out


def save_geotiff_unit(path, raster, geom):
    """A layer in [0, 1] stored as encode_unit values (1 byte per cell, 0 = no data) in an LV95
    GeoTIFF with scale and offset, so QGIS / GDAL read the values as 0..1."""
    import rasterio
    from rasterio.transform import from_origin

    with rasterio.open(path, "w", driver="GTiff", height=raster.shape[0], width=raster.shape[1],
                       count=1, dtype="uint8", crs="EPSG:2056", nodata=0,
                       transform=from_origin(geom["lv95_e0"], geom["lv95_n1"], geom["res_fine"], geom["res_fine"]),
                       compress="deflate", tiled=True, sparse_ok=True) as dst:
        dst.write(raster, 1)
        dst.scales = (1 / 254,)                     # value = (stored - 1) / 254
        dst.offsets = (-1 / 254,)


# ==========================================================================
# Tiles
# ==========================================================================
LAYERS = {
    "classes": {1, 2, 3},            # class values drawn in the layer; all others transparent
    "buildings": {4},
}

# Continuous layers: values in [0, 1] stored as uint8 1..255 (encode_unit), 0 = no data.
# Colour stops (value, RGB) and an opacity ramp (value -> alpha 0..1).
RAMPS = {
    "snow_prob": {"stops": [(0.0, (139, 69, 19)), (0.5, (240, 240, 240)), (1.0, (0, 190, 230))],
                  "alpha": lambda v: 1.0},
    "uncertainty": {"stops": [(0.0, (255, 69, 0)), (1.0, (255, 69, 0))],
                    "alpha": lambda v: v},          # sure = transparent, coin toss = opaque
}


def encode_unit(x):
    """Values in [0, 1] (NaN = no data) as uint8 1..255, 0 = no data."""
    v = np.zeros(x.shape, np.uint8)
    ok = np.isfinite(x)
    v[ok] = 1 + np.round(np.clip(x[ok], 0, 1) * 254).astype(np.uint8)
    return v


def _ramp_colour(stops, v):
    for (v0, c0), (v1, c1) in zip(stops[:-1], stops[1:]):
        if v <= v1:
            t = 0 if v1 == v0 else (v - v0) / (v1 - v0)
            return tuple(int(round(a + t * (b - a))) for a, b in zip(c0, c1))
    return stops[-1][1]


def _palette(layer):
    """(palette, transparency bytes) of a tile layer: class colours or a continuous ramp."""
    pal, alpha = [], []
    if layer in RAMPS:
        r = RAMPS[layer]
        pal += [0, 0, 0]
        alpha.append(0)                                         # 0 = no data
        for k in range(1, 256):
            v = (k - 1) / 254
            pal += list(_ramp_colour(r["stops"], v))
            alpha.append(int(round(255 * r["alpha"](v))))
    else:
        drawn = LAYERS[layer]
        for k in range(256):
            pal += list(CLASS_COLOURS.get(k, (0, 0, 0)))
            alpha.append(255 if k in drawn else 0)
    return pal, bytes(alpha)


def _css_ramp(layer, steps=11):
    """CSS linear-gradient of a ramp, for the legend (alpha included)."""
    r = RAMPS[layer]
    cols = []
    for i in range(steps):
        v = i / (steps - 1)
        c = _ramp_colour(r["stops"], v)
        cols.append(f"rgba({c[0]},{c[1]},{c[2]},{r['alpha'](v):.2f}) {v * 100:.0f}%")
    return "linear-gradient(to right, " + ", ".join(cols) + ")"


def _level(grid, s, ty0, tx0):
    """The zoom-zmax grid sampled every s pixels, padded to whole tiles of the lower zoom.
    Returns (array, tile x and y of its top left corner)."""
    H, W = grid.shape
    tx_l, ty_l = (tx0 * _TILE) // (s * _TILE), (ty0 * _TILE) // (s * _TILE)
    tx_r, ty_b = (tx0 * _TILE + W - 1) // (s * _TILE), (ty0 * _TILE + H - 1) // (s * _TILE)
    cols = np.arange(tx_l * _TILE, (tx_r + 1) * _TILE) * s + s // 2 - tx0 * _TILE
    rows = np.arange(ty_l * _TILE, (ty_b + 1) * _TILE) * s + s // 2 - ty0 * _TILE
    ok_c, ok_r = (cols >= 0) & (cols < W), (rows >= 0) & (rows < H)
    out = grid[np.ix_(np.clip(rows, 0, H - 1), np.clip(cols, 0, W - 1))]
    out[~ok_r, :] = 0
    out[:, ~ok_c] = 0
    return out, tx_l, ty_l


def write_tiles(grid, geom, tile_dir, layer="classes", workers=8, zmin=None):
    """Write XYZ tiles {z}/{x}/{y}.png (paletted PNGs) of one layer for zooms zmin..zmax.
    Tiles without any drawn pixel are skipped. The folder is replaced."""
    tile_dir = Path(tile_dir)
    old = None
    if tile_dir.exists():          # move aside, delete after writing (deleting directly can fail on macOS)
        old = tile_dir.with_name(f"{tile_dir.name}_old_{time.time_ns()}")
        tile_dir.rename(old)
    pal, alpha = _palette(layer)
    lut = np.frombuffer(alpha, np.uint8) > 0          # values that are drawn (not fully transparent)
    zmax = geom["tile_zmax"]
    zmin = geom["tile_zmin"] if zmin is None else zmin

    jobs = []
    for z in range(zmax, zmin - 1, -1):
        s = 2 ** (zmax - z)
        arr, tx_l, ty_l = (grid, geom["merc_tx0"], geom["merc_ty0"]) if s == 1 else \
            _level(grid, s, geom["merc_ty0"], geom["merc_tx0"])
        drawn_px = lut[arr]
        nty, ntx = arr.shape[0] // _TILE, arr.shape[1] // _TILE
        has = drawn_px.reshape(nty, _TILE, ntx, _TILE).any(axis=(1, 3))
        for j, i in zip(*np.nonzero(has)):
            jobs.append((z, tx_l + i, ty_l + j, arr[j * _TILE:(j + 1) * _TILE, i * _TILE:(i + 1) * _TILE]))

    def save(job):
        z, x, y, block = job
        path = tile_dir / str(z) / str(x) / f"{y}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        im = Image.fromarray(np.ascontiguousarray(block))
        im.putpalette(pal)
        im.save(path, transparency=alpha, compress_level=1)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(save, jobs))
    for d in tile_dir.parent.glob(f"{tile_dir.name}_old_*"):        # this and earlier leftovers
        shutil.rmtree(d, ignore_errors=True)
    print(f"{layer}: {len(jobs):,} tiles (zoom {zmin}-{zmax})")
    return len(jobs)


NOT_OBSERVED_TILE = "grey.png"          # shown for every tile that has no file (errorTileUrl)


def not_observed_tiles(grid, geom, tile_dir, workers=8, zmin=None):
    """The grey 'not observed' layer as XYZ tiles from the same grid and the same sampling as the
    other layers, so its edges line up with them at every zoom.

    Writing every grey tile would fill the whole bounding box, so only tiles that contain an edge
    are written. Fully observed tiles are one transparent PNG (hard links), fully unobserved tiles
    are not written at all: the map shows tile_dir/grey.png for every tile without a file, which
    also covers everything outside the grid."""
    tile_dir = Path(tile_dir)
    if tile_dir.exists():
        old = tile_dir.with_name(f"{tile_dir.name}_old_{time.time_ns()}")
        tile_dir.rename(old)
    tile_dir.mkdir(parents=True)
    pal = [*NOT_OBSERVED_COLOUR] + [0, 0, 0] * 255
    alpha = bytes([255] + [0] * 255)                  # 0 = not observed -> grey, everything else clear

    def png(block, path):
        im = Image.fromarray(np.ascontiguousarray(block))
        im.putpalette(pal)
        im.save(path, transparency=alpha, compress_level=1)

    png(np.zeros((_TILE, _TILE), np.uint8), tile_dir / NOT_OBSERVED_TILE)
    clear = tile_dir / "clear.png"
    png(np.ones((_TILE, _TILE), np.uint8), clear)

    zmax = geom["tile_zmax"]
    zmin = geom["tile_zmin"] if zmin is None else zmin
    edge_jobs, clear_jobs = [], []
    for z in range(zmax, zmin - 1, -1):
        s = 2 ** (zmax - z)
        arr, tx_l, ty_l = (grid, geom["merc_tx0"], geom["merc_ty0"]) if s == 1 else \
            _level(grid, s, geom["merc_ty0"], geom["merc_tx0"])
        nty, ntx = arr.shape[0] // _TILE, arr.shape[1] // _TILE
        grey = (arr == 0).reshape(nty, _TILE, ntx, _TILE)
        any_grey, all_grey = grey.any(axis=(1, 3)), grey.all(axis=(1, 3))
        for j, i in zip(*np.nonzero(any_grey & ~all_grey)):
            edge_jobs.append((z, tx_l + i, ty_l + j, arr[j * _TILE:(j + 1) * _TILE, i * _TILE:(i + 1) * _TILE]))
        for j, i in zip(*np.nonzero(~any_grey)):
            clear_jobs.append((z, tx_l + i, ty_l + j))

    def save_edge(job):
        z, x, y, block = job
        path = tile_dir / str(z) / str(x) / f"{y}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        png(block, path)

    def save_clear(job):
        z, x, y = job
        path = tile_dir / str(z) / str(x) / f"{y}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(clear, path)
        except OSError:
            shutil.copyfile(clear, path)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(save_edge, edge_jobs))
        list(ex.map(save_clear, clear_jobs))
    for d in tile_dir.parent.glob(f"{tile_dir.name}_old_*"):
        shutil.rmtree(d, ignore_errors=True)
    print(f"not observed: {len(edge_jobs):,} edge tiles, {len(clear_jobs):,} clear tiles (zoom {zmin}-{zmax})")
    return len(edge_jobs) + len(clear_jobs)


def building_tiles(geom, rebuild=False):
    """Tiles of the map-space buildings mask, written once next to the geometry cache.
    Returns the tile folder, or None if the geometry was built without buildings."""
    if len(geom.get("build_merc_cell", [])) == 0:
        return None
    tile_dir = Path(f"{geom['cache_stem']}_tiles_buildings_z{geom['tile_zmin']}-{geom['tile_zmax']}")
    if tile_dir.exists() and not rebuild:
        return tile_dir
    grid = np.zeros(geom["merc_shape"], np.uint8)
    grid.ravel()[geom["build_merc_cell"]] = 4
    write_tiles(grid, geom, tile_dir, layer="buildings")
    return tile_dir


# ==========================================================================
# Interactive map
# ==========================================================================
def _merc_to_latlon(x, y):
    return np.degrees(2 * np.arctan(np.exp(y / _R)) - np.pi / 2), np.degrees(x / _R)


def not_observed_overlay(grid, geom, path, step=4):
    """Grey 'not observed' layer as one paletted PNG on the Web Mercator grid (every step-th pixel).
    Returns the path and its folium bounds."""
    g = grid[step // 2::step, step // 2::step] == 0
    im = Image.fromarray(g.astype(np.uint8))
    im.putpalette([0, 0, 0, *NOT_OBSERVED_COLOUR] + [0] * (254 * 3))
    im.save(path, format="PNG", transparency=bytes([0, 255]))
    return str(path), _merc_bounds(geom, grid.shape)


def _merc_bounds(geom, shape):
    x0, y0, res = geom["merc_x0"], geom["merc_y0"], geom["merc_res"]
    south, west = _merc_to_latlon(x0, y0 - shape[0] * res)
    north, east = _merc_to_latlon(x0 + shape[1] * res, y0)
    return [[float(south), float(west)], [float(north), float(east)]]


def coarse_overlay(arr, geom, cmap, vmin, vmax, path):
    """An LV95 coarse-grid array (e.g. snow_frac) reprojected to Web Mercator, saved as PNG.
    NaN is transparent. Returns the path and its folium bounds."""
    from rasterio.transform import from_origin
    from rasterio.warp import calculate_default_transform, reproject, Resampling

    rc = geom["res_coarse"]
    nrow, ncol = arr.shape
    e0, n1 = geom["lv95_e0"], geom["lv95_n1"]
    t, w, h = calculate_default_transform("EPSG:2056", "EPSG:3857", ncol, nrow,
                                          e0, n1 - nrow * rc, e0 + ncol * rc, n1)
    out = np.full((h, w), np.nan, np.float32)
    reproject(arr.astype(np.float32), out, src_transform=from_origin(e0, n1, rc, rc), src_crs="EPSG:2056",
              dst_transform=t, dst_crs="EPSG:3857", resampling=Resampling.nearest,
              src_nodata=np.nan, dst_nodata=np.nan)
    rgba = cmap(np.clip((out - vmin) / (vmax - vmin), 0, 1))
    rgba[..., 3] = np.isfinite(out)
    x0, y0 = t * (0, 0)
    x1, y1 = t * (w, h)
    south, west = _merc_to_latlon(x0, y1)
    north, east = _merc_to_latlon(x1, y0)
    Image.fromarray((rgba * 255).astype(np.uint8)).save(path, format="PNG")
    return str(path), [[float(south), float(west)], [float(north), float(east)]]


# swisstopo WMTS layers (EPSG:3857): (layer id, name, format, highest native zoom)
BASE_MAPS = [
    ("ch.swisstopo.pixelkarte-grau", "swisstopo grey", "jpeg", 18),
    ("ch.swisstopo.pixelkarte-farbe", "swisstopo colour", "jpeg", 18),
    ("ch.swisstopo.pixelkarte-farbe-winter", "swisstopo winter", "jpeg", 18),
    ("ch.swisstopo.swissimage", "SWISSIMAGE aerial", "jpeg", 18),
    ("ch.swisstopo.swissalti3d-reliefschattierung", "swissALTI3D hillshade", "png", 17),
]
SWISSTOPO_OVERLAYS = [            # (layer id, name, format, highest native zoom, z-index of its pane)
    ("ch.swisstopo.hangneigung-ueber_30", "slope over 30°", "png", 17, 300),       # under the grey and the snow layers
    ("ch.swisstopo.swisstlm3d-wald", "forest (swissTLM3D)", "png", 17, 457),      # over the snow layers, under the buildings
]

LAYER_NAMES = {
    "classes": "classes",
    "snow_prob": "snow probability",
    "uncertainty": "uncertainty",
    "buildings": "buildings",
}
LAYER_Z = {"classes": 450, "snow_prob": 452, "uncertainty": 455, "buildings": 460}   # grey: 400
DEFAULT_SHOW = {"classes": True, "snow_prob": False, "uncertainty": False, "buildings": True}
DEFAULT_OPACITY = {"base": 1.0, "swisstopo overlay": 0.6, "not observed": 0.85,
                   "classes": 0.8, "snow_prob": 0.8, "uncertainty": 0.9, "buildings": 0.8}


def _swisstopo(layer, name, zmin, show=False, fmt="jpeg", max_native=18, overlay=False, opacity=1.0, pane=None):
    import folium
    return folium.TileLayer(
        tiles=f"https://wmts.geo.admin.ch/1.0.0/{layer}/default/current/3857/{{z}}/{{x}}/{{y}}.{fmt}",
        attr="© swisstopo", name=name, min_zoom=zmin, max_zoom=20, max_native_zoom=max_native,
        show=show, overlay=overlay, opacity=opacity, **({"pane": pane} if pane else {}))


def interactive_map(geom, grid, img_name, photo_path, out_dir, snow_frac=None, tile_dirs=None,
                    lens_px=180, lens_zoom=2, surf=None, reverse_step=2,
                    photo_shift=(0, 0), show=None, opacity=None, layer_names=None,
                    swisstopo_overlays=True, controls=True, info=None, class_labels=None):
    """Folium map: swisstopo base maps, 1 m layers from tiles (relative folders next to the HTML),
    grey 'not observed', optional coarse snow fraction, webcam marker, and the webcam image below
    the map with the cursor position marked in it.

    out_dir: folder of the HTML; the overlay PNGs are written there and embedded.
    tile_dirs: {layer: folder}, paths relative to the HTML. Layers: "classes", "snow_prob",
      "uncertainty", "buildings" (drawn in this order, buildings on top), and "not_observed"
      (from not_observed_tiles; without it, the grey layer is one coarser image as before).
    lens_px, lens_zoom: diameter (screen pixels) and magnification (relative to the full-resolution
      photo) of the magnifier at the marked position in the webcam image.
    surf: the surface map; if given, the cursor on the webcam image is also marked on the map
      (cross and circle), from a pixel -> map lookup sampled every reverse_step pixels.
    photo_path, photo_shift: the photo shown below the map, at any size, and the (dx, dy) shift that
      was applied to it (resized to 4260 x 800) to line it up with the surface map. The original
      high-resolution photo gives a sharper magnifier.
    show, opacity, layer_names: per layer, override DEFAULT_SHOW, DEFAULT_OPACITY, LAYER_NAMES.
    controls: one panel with the base maps, and visibility, opacity and legend per layer.
    info: {"title": ..., "lines": [...]} shown in a box at the top left and as the page title
      (what the map shows: single image or fusion, date and time; see predict.caption).
    class_labels: legend names of the classes, overriding CLASS_NAMES (e.g. for a fused day)."""
    import folium
    from matplotlib.colors import LinearSegmentedColormap
    from pyproj import Transformer

    show = {**DEFAULT_SHOW, **(show or {})}
    opacity = {**DEFAULT_OPACITY, **(opacity or {})}
    names = {**LAYER_NAMES, **(layer_names or {})}
    zmin, zmax = geom["tile_zmin"], geom["tile_zmax"]
    cam_lon, cam_lat = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True) \
        .transform(geom["cam_e"], geom["cam_n"])
    out_dir = Path(out_dir)
    tile_dirs = dict(tile_dirs or {})
    grey_dir = tile_dirs.pop("not_observed", None)
    bounds = _merc_bounds(geom, grid.shape)
    (s, w), (n, e) = bounds
    m_lat, m_lon = 0.2 * (n - s), 0.2 * (e - w)          # room to pan past the edges of the grid
    fmap = folium.Map(location=[cam_lat, cam_lon], zoom_start=14, tiles=None,
                      min_zoom=zmin, max_zoom=20, height="65%",
                      max_bounds=True, min_lat=s - m_lat, max_lat=n + m_lat,
                      min_lon=w - m_lon, max_lon=e + m_lon)   # no panning far away

    sliders = []                         # (label, [js variables], legend html, initial opacity, shown at start)
    base = [_swisstopo(lid, name, zmin, show=(i == 0), fmt=fmt, max_native=mz, opacity=opacity["base"])
            for i, (lid, name, fmt, mz) in enumerate(BASE_MAPS)]
    for b in base:
        b.add_to(fmap)
    base_rows = [(name, b.get_name()) for (_, name, _, _), b in zip(BASE_MAPS, base)]
    if swisstopo_overlays:
        for i, (lid, name, fmt, mz, z) in enumerate(SWISSTOPO_OVERLAYS):
            folium.map.CustomPane(f"swisstopo_overlay_{i}", z_index=z).add_to(fmap)
            t = _swisstopo(lid, name, zmin, fmt=fmt, max_native=mz, overlay=True,
                           opacity=opacity["swisstopo overlay"], pane=f"swisstopo_overlay_{i}")
            t.add_to(fmap)
            sliders.append((name, [t.get_name()], "", opacity["swisstopo overlay"], False))

    if grey_dir is not None:
        # not observed as tiles (not_observed_tiles): same grid and sampling as the other layers;
        # tiles without a file (fully grey, and everything outside the grid) show grey.png
        folium.map.CustomPane("not_observed", z_index=400).add_to(fmap)
        grey_t = folium.TileLayer(tiles=f"{grey_dir}/{{z}}/{{x}}/{{y}}.png", attr="webcam snow map",
                                  name="not observed", overlay=True, opacity=opacity["not observed"],
                                  min_zoom=zmin, max_zoom=20, max_native_zoom=zmax, pane="not_observed",
                                  error_tile_url=f"{grey_dir}/{NOT_OBSERVED_TILE}")
        grey_t.add_to(fmap)
        grey_vars = [grey_t.get_name()]
    else:
        # older version: the grid as one image (every 4th cell), plus grey far beyond it
        uri, _ = not_observed_overlay(grid, geom, out_dir / "not_observed.png")
        pad = 5                                                          # degrees
        grey = folium.FeatureGroup(name="not observed").add_to(fmap)
        grey_img = folium.raster_layers.ImageOverlay(uri, bounds=bounds, opacity=opacity["not observed"],
                                                     pixelated=True)
        grey_img.add_to(grey)
        grey_frame = folium.Polygon(
            locations=[[[s - pad, w - pad], [s - pad, e + pad], [n + pad, e + pad], [n + pad, w - pad]],
                       [[s, w], [n, w], [n, e], [s, e]]],               # outer ring, grid as a hole
            stroke=False, fill=True, fill_color="#808080", fill_opacity=opacity["not observed"],
            interactive=False,
        )
        grey_frame.add_to(grey)
        grey_vars = [grey_img.get_name(), grey_frame.get_name()]
    sliders.append(("not observed", grey_vars,
                    _swatch(NOT_OBSERVED_COLOUR, "sky, hidden, out of range"), opacity["not observed"], True))
    if snow_frac is not None:
        cmap = LinearSegmentedColormap.from_list("snow", ["saddlebrown", "cyan"])
        uri, bounds = coarse_overlay(snow_frac, geom, cmap, 0, 1, out_dir / "snow_fraction.png")
        sf = folium.raster_layers.ImageOverlay(uri, bounds=bounds, name=f"snow fraction ({geom['res_coarse']:g} m)",
                                               opacity=0.8, pixelated=True, show=False)
        sf.add_to(fmap)
        sliders.append((f"snow fraction ({geom['res_coarse']:g} m)", [sf.get_name()], "", 0.8, False))

    legends = {
        "classes": "".join(_swatch(CLASS_COLOURS[k], {**CLASS_NAMES, **(class_labels or {})}[k]) for k in (1, 2, 3)),
        "buildings": _swatch(CLASS_COLOURS[4], "permanent buildings"),
        "snow_prob": _colour_bar("snow_prob", "no snow", "snow"),
        "uncertainty": _colour_bar("uncertainty", "sure", "coin toss"),
    }
    for layer in sorted(tile_dirs, key=lambda k: LAYER_Z.get(k, 470)):
        pane = f"snow_{layer}"
        folium.map.CustomPane(pane, z_index=LAYER_Z.get(layer, 470)).add_to(fmap)
        t = folium.TileLayer(tiles=f"{tile_dirs[layer]}/{{z}}/{{x}}/{{y}}.png", attr="webcam snow map",
                             name=names.get(layer, layer), overlay=True, show=show.get(layer, True),
                             opacity=opacity.get(layer, 0.8), min_zoom=zmin, max_zoom=20,
                             max_native_zoom=zmax, pane=pane)
        t.add_to(fmap)
        sliders.append((names.get(layer, layer), [t.get_name()], legends.get(layer, ""), opacity.get(layer, 0.8),
                        show.get(layer, True)))

    folium.Marker([cam_lat, cam_lon], tooltip=f"webcam {img_name}",
                  icon=folium.Icon(color="red", icon="camera")).add_to(fmap)
    if info:
        _add_info_box(fmap, info)
    if controls:
        _add_layer_panel(fmap, base_rows, opacity["base"], sliders)
    else:
        folium.LayerControl(collapsed=False).add_to(fmap)
    reverse = _reverse_lookup(surf, geom, reverse_step) if surf is not None else None
    _add_webcam_panel(fmap, geom, img_name, photo_path, lens_px, lens_zoom, reverse, photo_shift)
    return fmap


def _swatch(rgb, label):
    return (f'<div class="sm-leg"><span style="display:inline-block;width:12px;height:12px;'
            f'background:rgb{tuple(rgb)};margin-right:5px;vertical-align:-2px;"></span>{label}</div>')


def _colour_bar(layer, left, right):
    return (f'<div class="sm-leg"><div style="height:10px;background:{_css_ramp(layer)};'
            f'border:1px solid #bbb;"></div><div style="display:flex;justify-content:space-between;">'
            f'<span>{left}</span><span>0.5</span><span>{right}</span></div></div>')


def _add_info_box(fmap, info):
    """What the map shows (title and lines), in a box at the top left and as the page title."""
    import folium
    from html import escape
    html = (f'<div style="font-weight:bold;font-size:13px;">{escape(info["title"])}</div>'
            + "".join(f'<div style="margin-top:2px;">{escape(l)}</div>' for l in info.get("lines", [])))
    script = f"""
window.addEventListener("load", function() {{
  const map = {fmap.get_name()};
  document.title = {json.dumps(info["title"])};
  const Info = L.Control.extend({{
    options: {{position: "topleft"}},
    onAdd: function() {{
      const div = L.DomUtil.create("div", "");
      div.style.cssText = "background: rgba(255,255,255,0.94); padding: 6px 9px; font: 11px sans-serif; " +
                          "border-radius: 4px; box-shadow: 0 1px 4px rgba(0,0,0,0.3); max-width: 340px;";
      div.innerHTML = {json.dumps(html)};
      L.DomEvent.disableClickPropagation(div);
      return div;
    }}
  }});
  new Info().addTo(map);
}});
"""
    fmap.get_root().script.add_child(folium.Element(script))


def _add_layer_panel(fmap, base_rows, base_opacity, sliders):
    """One panel (top right) instead of folium's layer list: the base maps as radio buttons with one
    opacity slider, and for each overlay a checkbox (visible or not), an opacity slider and its legend.
    base_rows: [(name, js variable)], the first one is shown at the start;
    sliders: [(label, [js variables], legend html, opacity, shown at the start)].
    The panel sets which layers are on the map at the start (folium's show=False only works
    together with its own layer list). Tile and image layers take setOpacity; the grey frame
    (a polygon) takes fillOpacity."""
    import folium
    js_base = ", ".join("{name: %s, layer: %s}" % (json.dumps(n), v) for n, v in base_rows)
    js_rows = ",\n    ".join(
        "{label: %s, layers: [%s], legend: %s, value: %d, show: %s}"
        % (json.dumps(lab), ", ".join(vs), json.dumps(leg), round(v * 100), "true" if sh else "false")
        for lab, vs, leg, v, sh in sliders)
    script = f"""
window.addEventListener("load", function() {{
  const map = {fmap.get_name()};
  const base = [{js_base}];
  const baseValue = {round(base_opacity * 100)};
  const rows = [
    {js_rows}
  ];
  const style = document.createElement("style");
  style.textContent = `
    .sm-box {{ background: rgba(255,255,255,0.94); padding: 6px 8px; font: 11px sans-serif;
              border-radius: 4px; box-shadow: 0 1px 4px rgba(0,0,0,0.3); width: 200px;
              max-height: calc(65vh - 30px); overflow-y: auto; }}
    .sm-box .sm-title {{ font-weight: bold; margin: 2px 0 3px; }}
    .sm-sec {{ font-weight: bold; margin: 6px 0 2px; border-top: 1px solid #ddd; padding-top: 4px; }}
    .sm-row {{ margin: 3px 0 6px; }}
    .sm-row input[type=range] {{ width: 100%; margin: 1px 0; }}
    .sm-head {{ display: flex; justify-content: space-between; align-items: center; }}
    .sm-head label, .sm-base label {{ cursor: pointer; }}
    .sm-base label {{ display: block; margin: 1px 0; }}
    .sm-leg {{ margin: 1px 0; color: #333; }}
    .sm-toggle {{ cursor: pointer; float: right; color: #666; font-weight: normal; }}
    .sm-fold {{ cursor: pointer; user-select: none; }}
    .sm-cur {{ float: right; font-weight: normal; color: #555; }}`;
  document.head.appendChild(style);

  // start: first base map and the overlays with show: true on the map, everything else off
  base.forEach((b, i) => {{ if (i === 0) map.addLayer(b.layer); else if (map.hasLayer(b.layer)) map.removeLayer(b.layer); }});
  rows.forEach(r => r.layers.forEach(l => {{ if (r.show) map.addLayer(l); else if (map.hasLayer(l)) map.removeLayer(l); }}));

  function setOpacity(layer, v) {{
    if (layer instanceof L.Polygon) layer.setStyle({{fillOpacity: v}});
    else if (layer.setOpacity) layer.setOpacity(v);
  }}
  function slider(parent, value, onInput) {{
    const head = parent.querySelector(".sm-head span.sm-pct");
    const input = L.DomUtil.create("input", "", parent);
    input.type = "range"; input.min = 0; input.max = 100; input.value = value;
    input.addEventListener("input", () => {{ head.textContent = input.value + "%"; onInput(input.value / 100); }});
    return input;
  }}

  const Panel = L.Control.extend({{
    options: {{position: "topright"}},
    onAdd: function() {{
      const div = L.DomUtil.create("div", "sm-box");
      div.innerHTML = '<div class="sm-title">Layers<span class="sm-toggle">hide</span></div>';
      const body = L.DomUtil.create("div", "", div);

      // base maps: one at a time, one opacity for all; collapsed, the heading shows the current one
      const bHead = L.DomUtil.create("div", "sm-sec sm-fold", body);
      const bBody = L.DomUtil.create("div", "", body);
      bBody.style.display = "none";
      const bName = () => (base.find(b => map.hasLayer(b.layer)) || {{name: ""}}).name;
      const bLabel = () => {{
        const open = bBody.style.display !== "none";
        bHead.innerHTML = (open ? "\\u25BE Base map" : "\\u25B8 Base map") + `<span class="sm-cur">${{open ? "" : bName()}}</span>`;
      }};
      bHead.addEventListener("click", () => {{
        bBody.style.display = bBody.style.display === "none" ? "" : "none";
        bLabel();
      }});
      const radios = L.DomUtil.create("div", "sm-base", bBody);
      base.forEach((b, i) => {{
        const lab = L.DomUtil.create("label", "", radios);
        lab.innerHTML = `<input type="radio" name="sm-base"> ${{b.name}}`;
        const r = lab.querySelector("input");
        r.checked = map.hasLayer(b.layer);
        r.addEventListener("change", () => {{
          base.forEach(o => {{ if (map.hasLayer(o.layer)) map.removeLayer(o.layer); }});
          map.addLayer(b.layer);
        }});
      }});
      const bRow = L.DomUtil.create("div", "sm-row", bBody);
      bRow.innerHTML = `<div class="sm-head"><span>opacity</span><span class="sm-pct">${{baseValue}}%</span></div>`;
      slider(bRow, baseValue, v => base.forEach(b => setOpacity(b.layer, v)));
      bLabel();

      // overlays: visible or not, opacity, legend
      L.DomUtil.create("div", "sm-sec", body).textContent = "Layers";
      rows.forEach(r => {{
        const row = L.DomUtil.create("div", "sm-row", body);
        row.innerHTML = `<div class="sm-head"><label><input type="checkbox"> ${{r.label}}</label>` +
                        `<span class="sm-pct">${{r.value}}%</span></div>`;
        const cb = row.querySelector("input");
        cb.checked = r.layers.some(l => map.hasLayer(l));
        cb.addEventListener("change", () => r.layers.forEach(l => {{
          if (cb.checked) map.addLayer(l); else if (map.hasLayer(l)) map.removeLayer(l);
        }}));
        slider(row, r.value, v => r.layers.forEach(l => setOpacity(l, v)));
        if (r.legend) row.insertAdjacentHTML("beforeend", r.legend);
      }});

      const toggle = div.querySelector(".sm-toggle");
      toggle.addEventListener("click", () => {{
        const hidden = body.style.display === "none";
        body.style.display = hidden ? "" : "none";
        toggle.textContent = hidden ? "hide" : "show";
      }});
      L.DomEvent.disableClickPropagation(div);
      L.DomEvent.disableScrollPropagation(div);
      return div;
    }}
  }});
  new Panel().addTo(map);
}});
"""
    fmap.get_root().script.add_child(folium.Element(script))


def _png24_b64(v):
    """uint32 values < 2**24 as an RGB PNG (base64)."""
    rgb = np.stack([(v >> 16) & 255, (v >> 8) & 255, v & 255], axis=-1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _reverse_lookup(surf, geom, step=2):
    """Image pixel -> Web Mercator position, every step-th pixel, for marking the map from the
    webcam image. Two RGB PNGs (x and y, 0.1 m steps from an origin just outside the grid, +1;
    0 = no terrain: sky, nearer than 10 m or beyond max_range)."""
    from pyproj import Transformer

    e = surf["lv95_e"][::step, ::step].astype(np.float64)
    n = surf["lv95_n"][::step, ::step].astype(np.float64)
    ok = (surf["valid_mask"][::step, ::step] & np.isfinite(e) & np.isfinite(n)
          & (surf["range_m"][::step, ::step] <= geom["settings"]["max_range"]))
    X, Y = np.zeros_like(e), np.zeros_like(n)
    X[ok], Y[ok] = Transformer.from_crs("EPSG:2056", "EPSG:3857", always_xy=True).transform(e[ok], n[ok])
    xo, yo = float(geom["merc_x0"]) - 1000, float(geom["merc_y0"]) + 1000
    vx = np.where(ok, np.round((X - xo) * 10) + 1, 0)
    vy = np.where(ok, np.round((yo - Y) * 10) + 1, 0)
    ok &= (vx > 0) & (vx < 2 ** 24) & (vy > 0) & (vy < 2 ** 24)
    vx = np.where(ok, vx, 0).astype(np.uint32)
    vy = np.where(ok, vy, 0).astype(np.uint32)
    return {"x": _png24_b64(vx), "y": _png24_b64(vy), "xo": xo, "yo": yo,
            "step": step, "shape": vx.shape}


def _add_webcam_panel(fmap, geom, img_name, photo_path, lens_px=180, lens_zoom=2, reverse=None,
                      photo_shift=(0, 0)):
    """The photo below the map. All lookups are in model pixels (4260 x 800, after the shift);
    the photo can have any size: a model pixel (col, row) is shown at the photo position of
    ((col - dx) mod W, row - dy), scaled to the photo's size."""
    import folium

    H, W = (int(v) for v in geom["img_shape"])
    DX, DY = (int(v) for v in photo_shift)
    with Image.open(photo_path) as im:
        PW, PH = im.size
        mime = Image.MIME.get(im.format, "image/jpeg")
    s = 2 ** (geom["tile_zmax"] - geom["lookup_zoom"])
    res = geom["merc_res"] * s
    p_rows, p_cols = -(-int(geom["merc_shape"][0]) // s), -(-int(geom["merc_shape"][1]) // s)
    photo = base64.b64encode(Path(photo_path).read_bytes()).decode()
    lookup = base64.b64encode(geom["panel_png"]).decode()
    rev = reverse or {"x": "", "y": "", "xo": 0.0, "yo": 0.0, "step": 1, "shape": (0, 0)}

    panel = f"""
<div id="webcam-panel" style="background:#222; padding:4px 0;">
  <div style="position:relative; width:100%;">
    <img id="webcam-img" src="data:{mime};base64,{photo}" style="width:100%; display:block;">
    <canvas id="webcam-canvas" style="position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:none;"></canvas>
  </div>
  <div id="webcam-info" style="color:#ddd; font:13px monospace; padding:3px 8px;">{img_name} – move the cursor over the map{" or the image" if reverse else ""}</div>
</div>
"""
    script = f"""
window.addEventListener("load", function() {{
  document.body.appendChild(document.getElementById("webcam-panel"));   // below the map
  const map = {fmap.get_name()};
  map.invalidateSize();                  // the map's size changed when the panel moved below it
  const W = {W}, H = {H};                  // model pixels (lookups)
  const PW = {PW}, PH = {PH}, DX = {DX}, DY = {DY};   // photo size and the shift applied to it
  const X0 = {float(geom["merc_x0"])!r}, Y0 = {float(geom["merc_y0"])!r}, RES = {float(res)!r}, LW = {p_cols}, LH = {p_rows};
  const R = {float(_R)!r};
  const LENS = {int(lens_px)}, ZOOM = {float(lens_zoom)!r};   // magnifier: diameter (screen px), magnification
  const img = document.getElementById("webcam-img");
  const cv = document.getElementById("webcam-canvas");
  const info = document.getElementById("webcam-info");

  let lk = null;                         // RGB = image pixel index + 1, 0 = not seen
  const lkImg = new Image();
  lkImg.onload = () => {{
    const c = document.createElement("canvas"); c.width = LW; c.height = LH;
    const ctx = c.getContext("2d"); ctx.drawImage(lkImg, 0, 0);
    lk = ctx.getImageData(0, 0, LW, LH).data;
  }};
  lkImg.src = "data:image/png;base64,{lookup}";

  // model pixel (col, row) -> position on the photo as a fraction of its width and height
  function frac(col, row) {{
    const c = ((col - DX) % W + W) % W;
    const r = Math.min(H - 1, Math.max(0, row - DY));
    return [(c + 0.5) / W, (r + 0.5) / H];
  }}
  // cursor on the displayed photo -> model pixel
  function modelPixel(fx, fy) {{
    const c = Math.min(W - 1, Math.floor(fx * W)), r = Math.min(H - 1, Math.floor(fy * H));
    return [((c + DX) % W + W) % W, Math.min(H - 1, Math.max(0, r + DY))];
  }}

  // copy a square of the photo (side s photo px at sx, sy) to a square of side d at (dx, dy);
  // wraps around the 360° seam in x, clips at the top and bottom
  function blit(ctx, sx, sy, s, dx, dy, d) {{
    const k = d / s;
    const y0 = Math.max(sy, 0), y1 = Math.min(sy + s, PH);
    if (y1 <= y0) return;
    const parts = sx < 0 ? [[sx, 0, sx + PW], [0, sx + s, 0]]
                : sx + s > PW ? [[sx, PW, sx], [PW, sx + s, 0]]
                : [[sx, sx + s, sx]];                 // [unwrapped start, end, photo x of start]
    for (const [ua, ub, ia] of parts) {{
      if (ub <= ua) continue;
      ctx.drawImage(img, ia, y0, ub - ua, y1 - y0,
                    dx + (ua - sx) * k, dy + (y0 - sy) * k, (ub - ua) * k, (y1 - y0) * k);
    }}
  }}

  function draw(col, row, lens = true) {{
    const dpr = window.devicePixelRatio || 1;
    const cw = img.clientWidth, ch = img.clientHeight;
    cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr);
    const ctx = cv.getContext("2d");
    ctx.scale(dpr, dpr);
    if (col < 0) return;
    const [fx, fy] = frac(col, row);
    const x = fx * cw, y = fy * ch;

    // magnifier: the photo around the pixel, enlarged, in a circle
    if (lens) {{
      const s = LENS / ZOOM;                            // side of the cropped square in image pixels
      ctx.save();
      ctx.beginPath(); ctx.arc(x, y, LENS / 2, 0, 2 * Math.PI); ctx.clip();
      ctx.fillStyle = "#222"; ctx.fillRect(x - LENS / 2, y - LENS / 2, LENS, LENS);
      ctx.imageSmoothingEnabled = false;
      blit(ctx, fx * PW - s / 2, fy * PH - s / 2, s, x - LENS / 2, y - LENS / 2, LENS);
      ctx.restore();
      ctx.strokeStyle = "white"; ctx.lineWidth = 2; ctx.globalAlpha = 0.9;
      ctx.beginPath(); ctx.arc(x, y, LENS / 2, 0, 2 * Math.PI); ctx.stroke();
    }}

    // cross and circle on top
    ctx.strokeStyle = "red";
    ctx.lineWidth = 1; ctx.globalAlpha = 0.6;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, ch); ctx.moveTo(0, y); ctx.lineTo(cw, y); ctx.stroke();
    ctx.lineWidth = 2; ctx.globalAlpha = 1;
    ctx.beginPath(); ctx.arc(x, y, 7, 0, 2 * Math.PI); ctx.stroke();
  }}

  map.on("mousemove", e => {{
    if (!lk) return;
    const x = R * e.latlng.lng * Math.PI / 180;
    const y = R * Math.log(Math.tan(Math.PI / 4 + e.latlng.lat * Math.PI / 360));
    const c = Math.floor((x - X0) / RES), r = Math.floor((Y0 - y) / RES);
    if (c >= 0 && c < LW && r >= 0 && r < LH) {{
      const i = (r * LW + c) * 4;
      const v = lk[i] * 65536 + lk[i + 1] * 256 + lk[i + 2];
      if (v > 0) {{
        const p = v - 1, row = Math.floor(p / W), col = p % W;
        draw(col, row);
        info.textContent = `${{e.latlng.lat.toFixed(5)}}, ${{e.latlng.lng.toFixed(5)}}  →  image row ${{row}}, column ${{col}}`;
        return;
      }}
    }}
    draw(-1, -1);
    info.textContent = `${{e.latlng.lat.toFixed(5)}}, ${{e.latlng.lng.toFixed(5)}}  →  not seen by the webcam`;
  }});
  map.on("mouseout", () => draw(-1, -1));
  window.addEventListener("resize", () => draw(-1, -1));

  // ---- image -> map: cursor on the webcam image, cross and circle on the map
  const RW = {rev["shape"][1]}, RH = {rev["shape"][0]}, STEP = {rev["step"]};
  if (RW > 0) {{
    const XO = {rev["xo"]!r}, YO = {rev["yo"]!r};
    let rx = null, ry = null;
    function decode(b64, done) {{
      const im = new Image();
      im.onload = () => {{
        const c = document.createElement("canvas"); c.width = RW; c.height = RH;
        const ctx = c.getContext("2d"); ctx.drawImage(im, 0, 0);
        done(ctx.getImageData(0, 0, RW, RH).data);
      }};
      im.src = "data:image/png;base64," + b64;
    }}
    decode("{rev["x"]}", d => rx = d);
    decode("{rev["y"]}", d => ry = d);

    const pane = map.createPane("cursorPane");
    pane.style.zIndex = 650; pane.style.pointerEvents = "none";
    const mark = L.layerGroup().addTo(map);
    function showOnMap(lat, lng) {{
      mark.clearLayers();
      if (lat === null) return;
      const b = map.getBounds();
      const line = {{pane: "cursorPane", color: "red", weight: 1, opacity: 0.6, interactive: false}};
      L.polyline([[lat, b.getWest()], [lat, b.getEast()]], line).addTo(mark);
      L.polyline([[b.getSouth(), lng], [b.getNorth(), lng]], line).addTo(mark);
      L.circleMarker([lat, lng], {{pane: "cursorPane", radius: 7, color: "red", weight: 2,
                                   fill: false, interactive: false}}).addTo(mark);
    }}

    img.addEventListener("mousemove", ev => {{
      if (!rx || !ry) return;
      const [col, row] = modelPixel(ev.offsetX / img.clientWidth, ev.offsetY / img.clientHeight);
      draw(col, row, false);
      const i = (Math.min(RH - 1, Math.floor(row / STEP)) * RW + Math.min(RW - 1, Math.floor(col / STEP))) * 4;
      const vx = rx[i] * 65536 + rx[i + 1] * 256 + rx[i + 2];
      const vy = ry[i] * 65536 + ry[i + 1] * 256 + ry[i + 2];
      if (vx > 0 && vy > 0) {{
        const x = XO + (vx - 1) / 10, y = YO - (vy - 1) / 10;
        const lng = x / R * 180 / Math.PI;
        const lat = (2 * Math.atan(Math.exp(y / R)) - Math.PI / 2) * 180 / Math.PI;
        showOnMap(lat, lng);
        info.textContent = `image row ${{row}}, column ${{col}}  →  ${{lat.toFixed(5)}}, ${{lng.toFixed(5)}}`;
      }} else {{
        showOnMap(null);
        info.textContent = `image row ${{row}}, column ${{col}}  →  no terrain on the map (sky, nearer than 10 m or beyond the range)`;
      }}
    }});
    img.addEventListener("mouseleave", () => {{ draw(-1, -1); showOnMap(null); }});
  }}
}});
"""
    fmap.get_root().html.add_child(folium.Element(panel))
    fmap.get_root().script.add_child(folium.Element(script))


def open_in_firefox(path):
    """Open a file in Firefox (macOS)."""
    subprocess.run(["open", "-a", "Firefox", str(Path(path).resolve())])
