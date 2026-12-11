# code partly written with the help of Claude (Anthropic)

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