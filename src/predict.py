# code partly made with the help of Claude (Anthropic)

"""
predict.py - one webcam image -> class probabilities and the per-pixel layers of the snow map.

Used by 4-2_image_to_map. Any image of a known station works:
- the usual 4260 x 800 images (7050-890711_20260225_1110UTC.jpg)
- other sizes (e.g. the high-resolution Tschuggen-2026_1205_154000.jpg, 10896 x 2048), which are
  resized to 4260 x 800 and shifted by the alignment stored for that size, so they line up with
  the fixed masks and the surface map

    from src import predict as pr

    im = pr.find_image(IMG)                               # path, station, size
    shift = pr.stored_shift(im["station"], im["size"])    # None if this size was never aligned
    img = pr.aligned_image(im["path"], shift)             # (800, 4260, 3) uint8
    probs = pr.predict_probs(img, im["stem"], run_dir, shift=shift)   # (4, 800, 4260), cached
    ignore = pr.fixed_ignore(im["station"])
    lay = pr.snow_layers(probs, ignore)                   # classes, snow probability, uncertainty

Class values: 0 = ignore (sky, buildings), 1 = no snow, 2 = snow, 3 = cloud/fog.

Snow probability and uncertainty
--------------------------------
Only snow against no snow is compared, as in 4-2_daily_fusion:
    s = P(snow) / (P(snow) + P(no snow))        0 = surely no snow, 1 = surely snow
    u = 1 - |2 s - 1|                           0 = sure, 1 = coin toss (s = 0.5)
Both are only defined where the ground was seen, i.e. where the class is snow or no snow.
Under cloud/fog, s compares two small probabilities and means nothing, so it is set to NaN there.
Softmax probabilities are usually overconfident: u ranks pixels by how sure the model is,
it is not a calibrated probability of being wrong.
"""
import inspect
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from .config import WEBCAM_DIR, FIX_MASK_DIR, TRAIN_DIR, STATIONS, FILENAME_RE, webcam_path

TARGET_SIZE = (4260, 800)          # (width, height) of the training panoramas, masks and surface map
WRAP_PAD = 284                     # columns appended for the 360° wrap, as in 3-1_data_preparation
REF_IMAGE = {"Tschuggen": "7050-890711_20260305_1400UTC.jpg"}   # image the surface map was fitted on
FIXED_MASKS = ("sky", "perm_build")

# Tschuggen-2026_1205_154000.jpg: <Station>-<YYYY>_<MMDD>_<HHMMSS>
NEW_NAME_RE = re.compile(r"^(?P<station>[A-Za-z]+)-(?P<year>\d{4})_(?P<month>\d{2})(?P<day>\d{2})_(?P<time>\d{6})")

# a fused day from 4-2_daily_fusion: 7050-890711_20261205_fused
FUSED_RE = re.compile(r"^(?P<code>\d+-\d+)_(?P<date>\d{8})_fused")
# times in the file names: (pattern, format, time zone label)
TIME_PATTERNS = [
    (re.compile(r"_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})UTC"), "%Y%m%d%H%M", "UTC"),        # 7050-890711_20260225_1110UTC
    (re.compile(r"(\d{4})_(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})"), "%Y%m%d%H%M%S", ""),    # Tschuggen-2026_1205_154000
]

Image.MAX_IMAGE_PIXELS = None


def image_time(name):
    """(datetime, time zone label) from a webcam file name, or (None, "").
    The usual names are in UTC; the time zone of the new names (Tschuggen-2026_1205_154000)
    is not stated in them (probably local time), so they get no label."""
    for rx, fmt, tz in TIME_PATTERNS:
        m = rx.search(Path(str(name)).name)
        if m:
            return datetime.strptime("".join(m.groups()), fmt), tz
    return None, ""


def is_fused(name):
    return bool(FUSED_RE.match(Path(str(name)).name))


# ==========================================================================
# Image and alignment
# ==========================================================================
def find_image(name):
    """Path, station and size of a webcam image.

    name: a file name in either naming scheme (the path is derived from it, as webcam_path does),
    or a full path to an image whose file name follows one of the schemes (the station is
    needed for the masks, the alignment and the surface map)."""
    p = Path(str(name)).expanduser()
    given = p if (p.is_absolute() or len(p.parts) > 1) else None
    fname = p.name
    if (m := FILENAME_RE.match(fname)) and m["code"] in STATIONS:
        station = STATIONS[m["code"]]
        path = given or webcam_path(fname)
    elif (m := NEW_NAME_RE.match(fname)) and m["station"] in STATIONS.values():
        station = m["station"]
        path = given or Path(WEBCAM_DIR) / station / m["month"] / m["day"] / fname
    else:
        raise ValueError(f"{fname}: no known station in the file name (stations: {', '.join(STATIONS.values())})")
    if not path.exists():
        raise FileNotFoundError(path)
    with Image.open(path) as im:
        size = im.size
    return {"path": path, "name": fname, "stem": path.stem, "station": station, "size": size}


def _alignment_file(station):
    return Path(FIX_MASK_DIR) / station / "alignment.json"


def stored_shift(station, size):
    """(dx, dy) at 4260 x 800 for images of this size, or None if this size was never aligned.
    The training size itself needs no alignment: (0, 0)."""
    if tuple(size) == TARGET_SIZE:
        return (0, 0)
    f = _alignment_file(station)
    if not f.exists():
        return None
    entry = json.loads(f.read_text()).get("sizes", {}).get(f"{size[0]}x{size[1]}")
    return None if entry is None else tuple(entry["shift_px"])


def save_shift(station, size, shift, checked_on=""):
    """Store the alignment of one image size in data/fixed_masks/<Station>/alignment.json."""
    f = _alignment_file(station)
    data = json.loads(f.read_text()) if f.exists() else {}
    data.setdefault("reference", REF_IMAGE.get(station, ""))
    data.setdefault("note", "shift_px: (dx, dy) in pixels at 4260 x 800, applied to the resized image "
                            "(dx wraps around the 360° seam). See src/predict.py.")
    data.setdefault("sizes", {})[f"{size[0]}x{size[1]}"] = {"shift_px": [int(shift[0]), int(shift[1])],
                                                           "checked_on": checked_on}
    f.write_text(json.dumps(data, indent=2))
    print(f"saved shift {tuple(shift)} for {size[0]} x {size[1]} images in {f}")


def shift_img(a, dx, dy):
    """Shift by dx columns (360° wrap) and dy rows (edge rows repeated)."""
    a = np.roll(a, dx, axis=1)
    if dy > 0:
        a = np.roll(a, dy, axis=0); a[:dy] = a[dy]
    elif dy < 0:
        a = np.roll(a, dy, axis=0); a[dy:] = a[dy - 1]
    return a


def load_resized(path, size=TARGET_SIZE):
    """RGB image resized to size (Lanczos); JPEGs are decoded at a reduced size first (fast)."""
    with Image.open(path) as im:
        im.draft("RGB", size)
        im = im.convert("RGB")
        if im.size != size:
            im = im.resize(size, Image.Resampling.LANCZOS)
        return np.array(im)


def aligned_image(path, shift):
    """The image at 4260 x 800, shifted so it lines up with the fixed masks and the surface map."""
    if shift is None:
        raise ValueError("no alignment for this image size: see the alignment section of 4-3_image_to_map")
    return shift_img(load_resized(path), *shift)


def _edges(rgb):
    g = rgb.astype(np.float32).mean(axis=2)
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy)


def estimate_shift(img, ref):
    """(dx, dy, peak): the further shift that moves img onto ref, from the phase correlation of
    their edge images (skyline, buildings and rock work across seasons better than colours).
    x wraps (360°), y is windowed. A low peak (fog, night) means the estimate is not reliable."""
    a, b = _edges(ref), _edges(img)
    win = np.hanning(a.shape[0])[:, None]
    a = (a - a.mean()) * win
    b = (b - b.mean()) * win
    F = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    r = np.fft.ifft2(F / np.maximum(np.abs(F), 1e-9)).real
    dy, dx = np.unravel_index(np.argmax(r), r.shape)
    dy = dy - r.shape[0] if dy > r.shape[0] // 2 else dy
    dx = dx - r.shape[1] if dx > r.shape[1] // 2 else dx
    return int(dx), int(dy), float(r.max())


def reference_image(station):
    """The image the surface map and the fixed masks were made on, at 4260 x 800."""
    return load_resized(webcam_path(REF_IMAGE[station]))


def fixed_ignore(station, kinds=FIXED_MASKS):
    """True where a fixed mask (sky, permanent buildings) excludes the pixel, at 4260 x 800."""
    from .snow_detection import _fixed_mask, _load_mask
    shape = (TARGET_SIZE[1], TARGET_SIZE[0])
    ignore = np.zeros(shape, bool)
    for kind in kinds:
        ignore |= _load_mask(_fixed_mask(station, kind), True, shape, kind)
    return ignore


# ==========================================================================
# Prediction
# ==========================================================================
def run_settings(run_dir):
    with open(Path(run_dir) / "run_settings.json") as f:
        return json.load(f)


def used_in_training(stem, dataset):
    """True if the image is in the training split of the dataset (then the map is not an independent result)."""
    return any((Path(TRAIN_DIR) / dataset / "geotiff" / "train").rglob(f"{stem}*"))


def _unwrap(p):
    """(C, H, W + WRAP_PAD) -> (C, H, W), the seam columns averaged over their two copies."""
    W = TARGET_SIZE[0]
    p = p.copy()
    p[:, :, :WRAP_PAD] = (p[:, :, :WRAP_PAD] + p[:, :, W:W + WRAP_PAD]) / 2
    return p[:, :, :W]


def _one_hot(cls, n):
    return (np.arange(n)[:, None, None] == cls[None]).astype(np.float32)


def predict_probs(img, stem, run_dir, checkpoint="best_model.pth", shift=(0, 0),
                  window_size=512, overlap=256, reuse=True):
    """Class probabilities (classes, 800, 4260) of an aligned image, without the fixed masks.

    Saved in <run_dir>/probabilities/pipeline/<stem>.tif (wrap-padded, as written by geoai) with
    the settings in <stem>.json, and reused on the next run if the model file, the shift and the
    window settings are unchanged. For an unshifted 4260 x 800 image, the probabilities from
    3-4a_testing (probabilities/val, /test) are reused as well if they are newer than the model.

    If this geoai version cannot write probabilities, the class map is turned into 0/1
    probabilities: the map still works, but snow probability and uncertainty are only 0 or 1."""
    import rasterio
    from rasterio.transform import Affine
    import geoai
    from .evaluation import read_probs

    run_dir = Path(run_dir)
    run = run_settings(run_dir)
    n_cls = run["num_classes"]
    model_path = run_dir / checkpoint
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    have_probs = "probability_path" in inspect.signature(geoai.semantic_segmentation).parameters

    cache = run_dir / "probabilities" / "pipeline"
    cache.mkdir(parents=True, exist_ok=True)
    prob_path, cls_path, meta_path = cache / f"{stem}.tif", cache / f"{stem}_class.tif", cache / f"{stem}.json"
    these = {"model": str(model_path), "model_mtime": model_path.stat().st_mtime, "shift_px": list(shift),
             "size": list(TARGET_SIZE), "window_size": window_size, "overlap": overlap,
             "have_probs": have_probs}

    if reuse:
        last = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if last == these and (prob_path.exists() if have_probs else cls_path.exists()):
            print(f"probabilities from probabilities/pipeline/{prob_path.name}")
            return _read(prob_path, cls_path, have_probs, n_cls)
        if tuple(shift) == (0, 0):
            for split in ("val", "test"):
                p = run_dir / "probabilities" / split / f"{stem}.tif"
                if p.exists() and p.stat().st_mtime > model_path.stat().st_mtime:
                    print(f"probabilities from probabilities/{split}/{p.name} (3-4a_testing)")
                    return _unwrap(read_probs(p, crop=False)).astype(np.float32)

    print(f"predicting {stem} with {run_dir.name}/{checkpoint} ...")
    arr = img.transpose(2, 0, 1)
    arr = np.concatenate([arr, arr[:, :, :WRAP_PAD]], axis=2)        # 360° wrap
    profile = {"driver": "GTiff", "height": arr.shape[1], "width": arr.shape[2], "count": 3,
               "dtype": "uint8", "transform": Affine(1, 0, 0, 0, -1, 0), "compress": "lzw"}
    with tempfile.TemporaryDirectory() as tmp:
        tif = Path(tmp) / f"{stem}.tif"
        with rasterio.open(tif, "w", **profile) as dst:
            dst.write(arr)
        geoai.semantic_segmentation(
            input_path=str(tif), output_path=str(cls_path), model_path=str(model_path),
            architecture=run["architecture"], encoder_name=run["encoder"],
            num_channels=run["num_channels"], num_classes=n_cls,
            window_size=window_size, overlap=overlap, batch_size=run["batch_size"],
            **({"probability_path": str(prob_path)} if have_probs else {}),
        )
    meta_path.write_text(json.dumps(these, indent=2))
    if not have_probs:
        print("this geoai version has no probability_path: snow probability and uncertainty are only 0 or 1")
    return _read(prob_path, cls_path, have_probs, n_cls)


def _read(prob_path, cls_path, have_probs, n_cls):
    import rasterio
    from .evaluation import read_probs
    if have_probs:
        return _unwrap(read_probs(prob_path, crop=False)).astype(np.float32)
    with rasterio.open(cls_path) as src:
        return _unwrap(_one_hot(src.read(1), n_cls))


# ==========================================================================
# Per-pixel layers
# ==========================================================================
def snow_layers(probs, ignore):
    """The per-pixel layers of the snow map, at 4260 x 800.

    Returns dict:
      classes      uint8, most likely class, 0 where a fixed mask applies
      snow_prob    float32 s = P(snow) / (P(snow) + P(no snow)), NaN unless the class is snow or no snow
      uncertainty  float32 u = 1 - |2 s - 1|, NaN where snow_prob is NaN
      ground       float32 P(snow) + P(no snow): how clearly the ground was seen (NaN where masked)"""
    classes = probs.argmax(axis=0).astype(np.uint8)
    classes[ignore] = 0
    ground = probs[1] + probs[2]
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(ground > 0, probs[2] / ground, np.nan).astype(np.float32)
    seen = (classes == 1) | (classes == 2)
    s[~seen] = np.nan
    u = (1 - np.abs(2 * s - 1)).astype(np.float32)
    ground = ground.astype(np.float32)
    ground[ignore] = np.nan
    return {"classes": classes, "snow_prob": s, "uncertainty": u, "ground": ground}


# ==========================================================================
# Fused days (4-2_daily_fusion) and the map caption
# created by Claude (Anthropic)
# ==========================================================================
def load_fused(name, run_dir):
    """A fused day from 4-2_daily_fusion, e.g. "7050-890711_20261205_fused", with the same per-pixel
    layers as snow_layers. From <run_dir>/fused/<YYYY-MM-DD>/:
      classes      the fused class map (FUSION in 4-2); 3 = not seen often enough (cloud/fog all day)
      snow_prob    the weighted mean of s over the day, NaN unless the class is snow or no snow
      uncertainty  1 - |2 s - 1| of that mean
    plus the median photo of the day (already aligned) and the fusion settings."""
    import rasterio

    m = FUSED_RE.match(Path(str(name)).name)
    if m is None:
        raise ValueError(f"{name}: not a fused day (<code>_<YYYYMMDD>_fused)")
    code, day = m["code"], datetime.strptime(m["date"], "%Y%m%d")
    prefix = f"{code}_{m['date']}"
    fdir = Path(run_dir) / "fused" / f"{day:%Y-%m-%d}"
    if not (fdir / "fusion_settings.json").exists():
        raise FileNotFoundError(f"no fusion of {day:%Y-%m-%d} for this run in {fdir}: run 4-2_daily_fusion first")
    settings = json.loads((fdir / "fusion_settings.json").read_text())
    with rasterio.open(fdir / f"{prefix}_fused_class.tif") as src:
        classes = src.read(1).astype(np.uint8)
    with rasterio.open(fdir / f"{prefix}_snow_mean.tif") as src:
        s = src.read(1).astype(np.float32)
    s[~np.isin(classes, [1, 2])] = np.nan
    times = sorted(t for t, _ in (image_time(n) for n in settings["images_used"]) if t is not None)
    tzs = {image_time(n)[1] for n in settings["images_used"]}
    return {"name": f"{prefix}_fused", "stem": f"{prefix}_fused", "station": STATIONS[code],
            "classes": classes, "snow_prob": s, "uncertainty": (1 - np.abs(2 * s - 1)).astype(np.float32),
            "photo": fdir / f"{prefix}_median.jpg", "settings": settings, "date": day,
            "times": times, "tz": tzs.pop() if len(tzs) == 1 else ""}


def _day(d):
    return f"{d.day} {d:%B %Y}"


def caption(dataset, run_name, image=None, fused=None):
    """Title and detail lines for the map: single image or fusion, date and time, station, model."""
    if fused is not None:
        st = fused["settings"]
        n, tz = len(st["images_used"]), f" {fused['tz']}" if fused["tz"] else ""
        span = (f", {fused['times'][0]:%H:%M}–{fused['times'][-1]:%H:%M}{tz}" if fused["times"] else "")
        title = f"Fusion of {n} images · {_day(fused['date'])}{span}"
        method = {"mean": "weighted mean", "vote": "majority vote"}.get(st.get("fusion"), st.get("fusion", ""))
        lines = [f"{fused['station']} · {method}, dropped: {', '.join(st.get('drop_weather', [])) or 'nothing'}",
                 f"model {run_name} ({dataset})",
                 "cloud/fog = not seen often enough during the day"]
    else:
        t, tz = image_time(image["name"])
        when = f"{_day(t)}, {t:%H:%M}{' ' + tz if tz else ''}" if t else "time unknown"
        title = f"Single image · {when}"
        lines = [f"{image['station']} · {image['name']}", f"model {run_name} ({dataset})"]
    return {"title": title, "lines": lines}
