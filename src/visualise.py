import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import base64, io, uuid
from PIL import Image


def levif(rgb, res, ref=None, title="", names=None,
            photo=True, zones=False, value=True, overlay=True, hist=True, diff=True,
            sunlit=False, shaded=False, unsure=False, rock=False,
            pc_diff=False, pc_lim=0.15):
    """Compare one or two results from pca_snow / pca_snow_zoned / threshold_snow.
    Panels, in order (ref first, then res, where both apply):
        photo    original image
        zones    foreground / background zones                 [zoned only]
        value    value map
        overlay  snow mask overlay
        sunlit   PCA step: sunlit snow (blue >= threshold)        [PCA only]
        shaded   PCA step: shaded snow (colour + blue range)      [PCA only]
        unsure   PCA step: unsure pixels, coloured by p           [PCA only]
        rock     PCA step: rock (blue < rock_ratio * red)         [PCA only]
        pc_diff  PC2 - PC3 map, colour range +-pc_lim             [PCA only]
        hist     blue histogram with threshold(s); one per zone if a
                 zoned result is passed
        diff     pixels that are snow in res but not in ref       [needs ref]
    Toggle panels with e.g. hist=False or shaded=True.
    names: derived from the results if not given."""

    def _method(r):
        if "zone" in r:
            return "PCA zoned"
        return "PCA" if "loadings" in r else "threshold"

    if names is None:
        if ref is None:
            names = (_method(res),)
        elif _method(res) == _method(ref):
            names = (f"{_method(res)} (res)", f"{_method(ref)} (ref)")
        else:
            names = (_method(res), _method(ref))

    pairs = [(res, names[0])] if ref is None else [(ref, names[1]), (res, names[0])]
    pca_pairs = [(r, n) for r, n in pairs if "category" in r]
    zoned_pairs = [(r, n) for r, n in pairs if "zone" in r]
    zone_names = ("foreground", "background")

    # ---- helpers ---------------------------------------------------------
    def _cbar(a, im, label=None):
        bg = a.inset_axes([0.005, 0.005, 0.195, 0.21])  # white box: x, y, width, height
        bg.set_facecolor("white")
        bg.patch.set_alpha(0.85)                        # 1 = fully opaque
        bg.set_xticks([]); bg.set_yticks([])
        for s in bg.spines.values():
            s.set_visible(False)

        cax = a.inset_axes([0.015, 0.13, 0.175, 0.05])  # the colour bar itself, inside the box
        cax.set_zorder(bg.get_zorder() + 1)
        cb = a.figure.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=8)
        if label:
            cb.set_label(label, fontsize=8)

    def _thr(r, zone_name):
        """Threshold of result r for a zone (unzoned results: their single threshold)."""
        t = r["threshold"]
        return t[zone_name] if isinstance(t, dict) else t

    # ---- panel drawers ---------------------------------------------------
    def _photo(a):
        a.imshow(rgb)
        a.set_title(title)

    def _zones(a, r, name):
        zm = r["zone"]
        a.imshow(rgb)
        a.imshow(np.ma.masked_where(zm < 0, zm), cmap=ListedColormap(["tab:green", "tab:purple"]),
                 vmin=0, vmax=1, alpha=0.4)
        a.set_title(f"{name}: zones (green = foreground, purple = background, uncoloured = excluded)")

    def _value(a, r, name):
        a.imshow(r["value"], cmap="viridis", vmin=0, vmax=1)
        a.set_title(f"{name}: value (1 snow, 0 no snow, between = unsure, white = masked)")

    def _overlay(a, r, name):
        a.imshow(rgb)
        a.imshow(np.ma.masked_where(~r["mask"], r["mask"]), cmap="autumn", alpha=0.5)
        a.set_title(f"{name}: snow mask overlay")

    def _step(a, r, name, code, colour, label):
        m = r["category"] == code
        a.imshow(rgb)
        a.imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([colour]), alpha=0.6)
        a.set_title(f"{name}: {label} ({m[r['valid']].mean():.1%} of used pixels)")

    def _unsure(a, r, name):
        m = r["category"] == 3
        a.imshow(rgb)
        im = a.imshow(np.ma.masked_where(~m, r["value"]), cmap="viridis", vmin=0, vmax=1, alpha=0.8)
        _cbar(a, im, "p")
        v = r["valid"]
        a.set_title(f"{name}: unsure, colour = p ({m[v].mean():.1%} of used pixels, "
                    f"{(m & r['mask'])[v].mean():.1%} counted as snow)")

    def _pc_diff(a, r, name):
        im = a.imshow(r["pc_diff"], cmap="RdBu_r", vmin=-0.15, vmax=0.15)
        _cbar(a, im, "PC2 - PC3")
        a.set_title(f"{name}: PC2 - PC3 (red = shaded-snow side)")

    def _hist(a):
        # one group per zone if any result is zoned, else one group for all pixels
        if zoned_pairs:
            zm = zoned_pairs[0][0]["zone"]
            groups = [(zn, zm == i, zn) for i, zn in enumerate(zone_names) if (zm == i).any()]
        else:
            groups = [("all used pixels", res["valid"], None)]

        gs = a.get_subplotspec().subgridspec(1, len(groups), wspace=0.08)
        fig_ = a.figure
        a.remove()                                      # replaced by one axes per group
        styles = [dict(color="r"), dict(color="orange", ls="--")]
        for k, (label, pix, zn) in enumerate(groups):
            h = fig_.add_subplot(gs[0, k])
            h.hist(rgb[..., 2][pix], bins=256, range=(0, 256))
            for (r, n), st in zip(pairs, styles):
                t = _thr(r, zn)
                h.axvline(t, label=f"{n} threshold = {t}", **st)
            h.legend(fontsize=8)
            h.set_title(f"blue histogram: {label}")

    def _diff(a):
        added = res["mask"] & ~ref["mask"]
        a.imshow(rgb)
        a.imshow(np.ma.masked_where(~added, added), cmap="cool", alpha=0.6)
        a.set_title(f"snow in {names[0]} but not in {names[1]} "
                    f"({added[res['valid']].mean():.1%} of used pixels)")

    # ---- build panel list ------------------------------------------------
    panels = []
    if photo:
        panels.append(_photo)
    if zones:
        panels += [lambda a, r=r, n=n: _zones(a, r, n) for r, n in zoned_pairs]
    if value:
        panels += [lambda a, r=r, n=n: _value(a, r, n) for r, n in pairs]
    if overlay:
        panels += [lambda a, r=r, n=n: _overlay(a, r, n) for r, n in pairs]
    for flag, code, colour, label in [(sunlit, 1, "yellow", "sunlit snow"),
                                      (shaded, 2, "magenta", "shaded snow"),
                                      (rock, 0, "red", "rock")]:
        if flag:
            panels += [lambda a, r=r, n=n, c=code, col=colour, l=label: _step(a, r, n, c, col, l)
                       for r, n in pca_pairs]
    if unsure:
        panels += [lambda a, r=r, n=n: _unsure(a, r, n) for r, n in pca_pairs]
    if pc_diff:
        panels += [lambda a, r=r, n=n: _pc_diff(a, r, n) for r, n in pca_pairs]
    if hist:
        panels.append(_hist)
    if diff and ref is not None:
        panels.append(_diff)
    if not panels:
        raise ValueError("No panels selected")

    fig, ax = plt.subplots(len(panels), 1, figsize=(16, 3.5 * len(panels)),
                           squeeze=False, layout="constrained")
    for a, draw in zip(ax[:, 0], panels):
        a.axis("off")
        draw(a)
    return fig


_SWIPE_HTML = """
<div style="font-family:sans-serif">
  <div style="margin:4px 0;font-weight:bold">__TITLE__</div>
  <div id="__ID__" style="position:relative;width:100%;line-height:0;user-select:none;
       cursor:ew-resize;touch-action:none">
    <img src="__ORIG__" draggable="false" style="width:100%;display:block">
    <img src="__OVER__" class="ov" draggable="false"
         style="position:absolute;top:0;left:0;width:100%;clip-path:inset(0 50% 0 0)">
    <div class="bar" style="position:absolute;top:0;bottom:0;left:50%;width:2px;margin-left:-1px;
         background:white;box-shadow:0 0 3px rgba(0,0,0,.7)"></div>
  </div>
  <div style="margin-top:6px;font-size:12px">__LEGEND__
    <span style="margin-left:16px;color:#777">overlay left &middot; original right &middot; drag to compare</span></div>
</div>
<script>
(function () {
  const box = document.getElementById("__ID__");
  const ov = box.querySelector(".ov"), bar = box.querySelector(".bar");
  let drag = false;
  function set(e) {
    const r = box.getBoundingClientRect();
    const p = Math.max(0, Math.min(100, (e.clientX - r.left) / r.width * 100));
    ov.style.clipPath = "inset(0 " + (100 - p) + "% 0 0)";
    bar.style.left = p + "%";
  }
  box.addEventListener("pointerdown", e => { drag = true; box.setPointerCapture(e.pointerId); set(e); });
  box.addEventListener("pointermove", e => { if (drag) set(e); });
  box.addEventListener("pointerup", () => { drag = false; });
  box.addEventListener("pointercancel", () => { drag = false; });
})();
</script>
"""


def overlay_swipe(rgb, mask, valid=None, alpha=0.5, title=None, colours=None,
                  max_width=None, quality=90):
    """Before/after swipe of the original image and the mask overlay.
    Drag anywhere on the image to move the divide (runs in the browser, live).

    mask : the method's output dict (uses "mask" and "valid"),
           a bool HxW array (True = snow) plus `valid`,
           or a label HxW with 0 / 1 / 255.
    max_width : downscale the display to this width in px (smaller output).
    """
    from IPython.display import HTML, display

    if isinstance(mask, dict):
        valid = mask.get("valid") if valid is None else valid
        mask = mask["mask"]
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    mask = np.asarray(mask)
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"mask {mask.shape} and image {rgb.shape[:2]} differ in size")
    if mask.dtype != bool:                                   # label 0 / 1 / 255
        valid = (mask != 255) if valid is None else valid
        mask = mask == 1
    valid = np.ones(mask.shape, bool) if valid is None else np.asarray(valid, bool)
    if valid.shape != mask.shape:
        raise ValueError(f"valid {valid.shape} and mask {mask.shape} differ in size")

    colours = colours or {"snow": (26, 153, 255), "no snow": (255, 115, 0),
                          "ignore": (128, 128, 128)}
    colour = np.empty(rgb.shape, dtype=float)
    colour[mask & valid] = colours["snow"]
    colour[~mask & valid] = colours["no snow"]
    colour[~valid] = colours["ignore"]
    blended = ((1 - alpha) * rgb + alpha * colour).round().astype(np.uint8)

    def to_uri(arr):
        im = Image.fromarray(arr)
        if max_width and im.width > max_width:
            im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    legend = "".join(
        f'<span style="display:inline-block;width:10px;height:10px;margin:0 4px 0 10px;'
        f'background:rgb{tuple(c)}"></span>{k}' for k, c in colours.items())
    html = (_SWIPE_HTML.replace("__ID__", f"swipe-{uuid.uuid4().hex[:8]}")
                       .replace("__TITLE__", title or "")
                       .replace("__ORIG__", to_uri(rgb))
                       .replace("__OVER__", to_uri(blended))
                       .replace("__LEGEND__", legend))
    display(HTML(html))
