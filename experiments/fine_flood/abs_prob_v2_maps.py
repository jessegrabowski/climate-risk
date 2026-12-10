"""
Combined map set for the flood-chance map v2 (9 Dec 2026 night): satellite probability v2 (monotone terrain curve, districts borrowed across the
four countries) above the JRC river flood hazard chance, one fixed log colour scale (0.1% to 50% per year) on every panel.

Colours: districts with a footprint = full colour; districts filled by the pooled model = faded (white veil); districts neither observed nor
modelled (none after fix 3, kept as the fallback label) = light grey "no satellite flood data"; near-permanent water and persistently flooded
pixels = dark grey. HAZARD layers only and HISTORICAL (satellite record 2000-2018): not scaled by year. The satellite layer is a lower bound
(cloud, small floods and flooded forest missed); the JRC layer covers rivers above a minimum catchment only (no flash floods, no pluvial flooding)
and is a lower bound (chance at least 1/T). Vietnam's delta/coastal terrain ranking is weak (AUC about 0.65).

Usage: ``pixi run python -I experiments/fine_flood/abs_prob_v2_maps.py``
Output: results/2026-12-08-fine-flood/abs2-map-all.png and abs2-map-<ISO>.png
"""

import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import ListedColormap, LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from absolute_probability_maps import shrink

OUT = Path("data/processed/fine_flood")
ISOS = ("LAO", "KHM", "VNM", "THA")
VMIN, VMAX = 1e-3, 0.5
TICKS = ([1e-3, 1e-2, 1e-1, 0.5], ["0.1%", "1%", "10%", "50%"])


def draw(ax, iso, layer):
    z = np.load(OUT / f"flood_probability_v2_{iso.lower()}.npz")
    ox, oy = z["origin"]
    ny, nx = z["p_median"].shape
    extent = (ox, ox + nx * c.STEP, oy - ny * c.STEP, oy)
    if layer == "sat":
        p = shrink(z["p_median"])
    else:
        p = shrink(np.load(OUT / f"jrc_probability_{iso.lower()}.npz")["p_jrc"])
    status = shrink(z["status"].astype("float32"), how="max")
    grey = shrink(z["persistent_or_permanent"].astype("float32"), how="max") > 0
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_under("#f4f4f4")
    img = ax.imshow(p, cmap=cmap, norm=LogNorm(vmin=VMIN, vmax=VMAX), extent=extent, interpolation="nearest")
    if layer == "sat":
        ax.imshow(
            np.where(status == 2, 1.0, np.nan),
            cmap=ListedColormap(["white"]),
            vmin=0,
            vmax=1,
            alpha=0.45,
            extent=extent,
            interpolation="nearest",
        )
        ax.imshow(
            np.where(status == 3, 1.0, np.nan),
            cmap=ListedColormap(["#cfcfcf"]),
            vmin=0,
            vmax=1,
            extent=extent,
            interpolation="nearest",
        )
        ax.imshow(
            np.where(grey, 1.0, np.nan),
            cmap=ListedColormap(["#4d4d4d"]),
            vmin=0,
            vmax=1,
            extent=extent,
            interpolation="nearest",
        )
    ax.set_xticks([])
    ax.set_yticks([])
    return img


def main() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(20, 15), gridspec_kw=dict(width_ratios=[0.7, 0.8, 0.55, 0.8]))
    for j, iso in enumerate(ISOS):
        img = draw(axes[0, j], iso, "sat")
        draw(axes[1, j], iso, "jrc")
        axes[0, j].set_title(f"{iso}: satellite record 2000-2018 x terrain, v2", fontsize=9)
        axes[1, j].set_title(f"{iso}: JRC river flood hazard maps (chance at least 1/T)", fontsize=9)
        solo, sa = plt.subplots(1, 2, figsize=(11, 8))
        i2 = draw(sa[0], iso, "sat")
        draw(sa[1], iso, "jrc")
        sa[0].set_title(f"{iso}: satellite record v2 (lower bound)", fontsize=8)
        sa[1].set_title(f"{iso}: JRC river flood hazard (rivers above a minimum catchment)", fontsize=8)
        cb2 = solo.colorbar(i2, ax=sa, shrink=0.6, extend="both")
        cb2.set_ticks(TICKS[0])
        cb2.set_ticklabels(TICKS[1])
        solo.suptitle("Annual flood chance, historical hazard layers (not scaled by year; not a loss map)", fontsize=9)
        solo.savefig(c.RESULTS / f"abs2-map-{iso}.png", dpi=110, bbox_inches="tight")
        plt.close(solo)
    cb = fig.colorbar(img, ax=axes, shrink=0.4, extend="both", pad=0.01)
    cb.set_label("chance per year of being under water in a flood (same log scale on every panel)")
    cb.set_ticks(TICKS[0])
    cb.set_ticklabels(TICKS[1])
    fig.suptitle(
        "Annual flood chance at 250 m: HISTORICAL HAZARD layers, not scaled by year, not a loss map. Top: satellite record (lower bound: cloud, small floods and flooded forest missed); faded = districts without footprints, filled from district features pooled over four countries; dark grey = permanent or persistently flooded pixels.\n"
        "Bottom: JRC river flood hazard maps (chance at least 1/T for T = 10 to 500 years): rivers above a minimum catchment only, no flash floods or pluvial flooding. Vietnam delta/coastal terrain ranking is weak (AUC about 0.65).",
        fontsize=9,
    )
    fig.savefig(c.RESULTS / "abs2-map-all.png", dpi=100, bbox_inches="tight")


if __name__ == "__main__":
    main()
