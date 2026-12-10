"""
Maps of the absolute annual flood probability at 250 m (LAO, KHM, VNM, THA), from ``absolute_probability_country.py`` (9 Dec 2026).

One fixed log colour scale on every map (0.1% to 50% per year), so a pixel in Laos and one in the Mekong delta read the same. Near-permanent
water (JRC permanent water, and pixels flooded in at least half of 4 or more observed events: paddy, Tonle Sap, Mekong floodplain) is dark grey.
Districts that no footprint reached are hatched (level = country average). HAZARD layer only: the satellite flooded share failed as a loss key,
and the probability is a lower bound (cloud, small floods and flooded forest are missed). Vietnam's delta/coastal terrain ranking is weak (AUC about 0.65).

Usage: ``pixi run python -I experiments/fine_flood/absolute_probability_maps.py``
Output: results/2026-12-08-fine-flood/abs-prob-map-<ISO>.png and abs-prob-map-all.png
"""

import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import ListedColormap, LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

OUT = Path("data/processed/fine_flood")
ISOS = ("LAO", "KHM", "VNM", "THA")
VMIN, VMAX = 1e-3, 0.5
NOTE = {
    "LAO": "26 footprints; 62 of 142 districts not reached",
    "KHM": "47 footprints; Tonle Sap floodplain largely grey",
    "VNM": "terrain ranking weak in delta/coastal districts (AUC about 0.65)",
    "THA": "Chao Phraya plain ranking weaker (AUC about 0.71)",
}


def shrink(a, f=3, how="mean"):
    """Block-reduce a 2-D array by factor f for drawing (the figure has far fewer pixels than the 250 m grid)."""
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    b = a[:ny, :nx].reshape(ny // f, f, nx // f, f).astype("float32")
    if how == "max":
        return np.nanmax(b, axis=(1, 3)) if np.isfinite(b).any() else b[:, 0, :, 0]
    with np.errstate(all="ignore"):
        return np.nanmean(b, axis=(1, 3))


def draw(ax, iso, vmin=VMIN, vmax=VMAX):
    z = np.load(OUT / f"flood_probability_250m_{iso.lower()}.npz")
    ox, oy = z["origin"]
    ny, nx = z["p_median"].shape
    p = shrink(z["p_median"])
    grey = shrink(z["persistent_or_permanent"].astype("float32"), how="max") > 0
    seen = shrink(z["events_observed"][z["district"]].astype("float32"), how="max")
    dist = shrink(z["district"].astype("float32"), how="max")
    extent = (ox, ox + nx * c.STEP, oy - ny * c.STEP, oy)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_under("#f4f4f4")
    img = ax.imshow(p, cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax), extent=extent, interpolation="nearest")
    ax.imshow(
        np.where(grey, 1.0, np.nan),
        cmap=ListedColormap(["#4d4d4d"]),
        vmin=0,
        vmax=1,
        extent=extent,
        interpolation="nearest",
    )
    nodata = np.where(np.isfinite(p) & (dist > 0) & (seen == 0), 1.0, np.nan)
    ax.imshow(
        nodata, cmap=ListedColormap(["#7aa6c2"]), vmin=0, vmax=1, alpha=0.35, extent=extent, interpolation="nearest"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    return img


def main() -> None:
    summary = (
        pd.concat([pd.read_csv(f) for f in sorted(c.RESULTS.glob("abs-prob-summary-*.csv"))])
        .drop_duplicates("iso", keep="last")
        .set_index("iso")
    )
    fig, axes = plt.subplots(1, 4, figsize=(20, 9), gridspec_kw=dict(width_ratios=[0.7, 0.8, 0.55, 0.8]))
    for ax, iso in zip(axes, ISOS):
        img = draw(ax, iso)
        s = summary.loc[iso]
        ax.set_title(
            f"{iso}: {int(s.events)} events; flooded in a typical year about {s.flooded_km2_median:,.0f} km2\n{NOTE[iso]}",
            fontsize=8,
        )
        solo, sa = plt.subplots(figsize=(6.5, 9))
        i2 = draw(sa, iso)
        cb2 = solo.colorbar(i2, ax=sa, shrink=0.6, extend="both")
        cb2.set_label("chance per year of being under water in a satellite-visible flood")
        cb2.set_ticks([1e-3, 1e-2, 1e-1, 0.5])
        cb2.set_ticklabels(["0.1%", "1%", "10%", "50%"])
        sa.set_title(
            f"{iso}: annual flood probability at 250 m (lower bound, hazard only)\nGlobal Flood Database 2000-2018 x HAND terrain index; dark grey = near-permanent water\n{NOTE[iso]}",
            fontsize=8,
        )
        solo.savefig(c.RESULTS / f"abs-prob-map-{iso}.png", dpi=120, bbox_inches="tight")
        plt.close(solo)
    cb = fig.colorbar(img, ax=axes, shrink=0.5, extend="both", pad=0.01)
    cb.set_label("chance per year of being under water in a satellite-visible flood (same log scale on every map)")
    cb.set_ticks([1e-3, 1e-2, 1e-1, 0.5])
    cb.set_ticklabels(["0.1%", "1%", "10%", "50%"])
    fig.suptitle(
        "Annual flood probability at 250 m: a HAZARD layer, not a loss map (satellite flooded share failed as a loss key). Lower bound: clouds, small floods and flooded forest are missed.\n"
        "Global Flood Database 2000-2018 x terrain index. Dark grey: permanent water and pixels flooded in at least half of observed events (paddy, floodplain). Blue shade: no footprint reached the district (country average).",
        fontsize=9,
    )
    fig.savefig(c.RESULTS / "abs-prob-map-all.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
