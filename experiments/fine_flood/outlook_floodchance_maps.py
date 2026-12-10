"""
Flood-chance images for the Country Outlook, for countries (or blocks) that pass the per-country rule (10 Dec 2026).
Display rule: below 0.5% a year = one pale class "low or not detected"; above it a common log scale 0.5% to 50%; model-filled districts faded;
dark grey = permanent water (or salt flat / ephemeral lake); light grey = no data; blocks of a country that fail the rule are shown as "not shown" (pale hatched).
Caption: historical satellite record 2000-2018, lower bound, flash floods and pluvial floods missed, hazard not loss.
Reads results/2026-12-08-fine-flood/flood_chance_rule_units.csv. Output: outlook-assets/floodchance_<ISO>.png
Usage: ``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/outlook_floodchance_maps.py``
"""

import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from absolute_probability_maps import shrink
from flood_chance_rule import COUNTRIES, FITTED

OUT = Path("data/processed/fine_flood")
LOW = 0.005
CAPTION = (
    "Annual chance of being under water in a flood, historical satellite record 2000-2018 (Global Flood Database v3) combined with terrain (Copernicus DEM). "
    "A lower bound: flash floods and pluvial (surface-water) floods are missed. Hazard, not loss."
)


def main() -> None:
    units = pd.read_csv(c.RESULTS / "flood_chance_rule_units.csv").set_index("unit")
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_under("#fdf3dc")  # the pale class
    for iso, us in COUNTRIES.items():
        passing = [u for u in us if units.loc[u, "verdict"] == "pass"]
        if not passing:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 9))
        xs, ys = [], []
        img = None
        for u in us:
            if u not in FITTED:
                continue
            tag = FITTED[u]
            z = np.load(OUT / f"flood_probability_v2_{u.lower()}{tag}.npz")
            ox, oy = z["origin"]
            ny, nx = z["p_median"].shape
            ext = (ox, ox + nx * c.STEP, oy - ny * c.STEP, oy)
            xs += [ext[0], ext[1]]
            ys += [ext[2], ext[3]]
            if u in passing:
                p = shrink(z["p_median"])
                st = shrink(z["status"].astype("float32"), how="max")
                gr = shrink(z["persistent_or_permanent"].astype("float32"), how="max") > 0
                img = ax.imshow(p, cmap=cmap, norm=LogNorm(vmin=LOW, vmax=0.5), extent=ext, interpolation="nearest")
                ax.imshow(
                    np.where(st == 2, 1.0, np.nan),
                    cmap=ListedColormap(["white"]),
                    vmin=0,
                    vmax=1,
                    alpha=0.45,
                    extent=ext,
                    interpolation="nearest",
                )
                ax.imshow(
                    np.where(st == 3, 1.0, np.nan),
                    cmap=ListedColormap(["#cfcfcf"]),
                    vmin=0,
                    vmax=1,
                    extent=ext,
                    interpolation="nearest",
                )
                ax.imshow(
                    np.where(gr, 1.0, np.nan),
                    cmap=ListedColormap(["#4d4d4d"]),
                    vmin=0,
                    vmax=1,
                    extent=ext,
                    interpolation="nearest",
                )
            else:
                e = np.load(OUT / f"pixel_exposure_{u.lower()}.npz")["district"]
                mask = shrink((e > 0).astype("float32"), how="max") > 0
                ax.imshow(
                    np.where(mask, 1.0, np.nan),
                    cmap=ListedColormap(["#ececec"]),
                    vmin=0,
                    vmax=1,
                    extent=ext,
                    interpolation="nearest",
                )
        ax.set_xlim(min(xs), max(xs))
        ax.set_ylim(min(ys), max(ys))
        ax.set_xticks([])
        ax.set_yticks([])
        part = (
            ""
            if len(passing) == len([u for u in us if u in FITTED])
            else f" (only {', '.join(passing)} shown; other parts of the country fail the rule)"
        )
        ax.set_title(f"{iso}: annual flood chance{part}", fontsize=10)
        cb = fig.colorbar(img, ax=ax, shrink=0.6, extend="min", pad=0.02)
        cb.set_ticks([0.005, 0.01, 0.05, 0.1, 0.5])
        cb.set_ticklabels(["0.5%", "1%", "5%", "10%", "50%"])
        cb.set_label("chance per year (log scale); below 0.5%: low or not detected (pale)")
        ax.legend(
            handles=[
                Patch(facecolor="#fdf3dc", edgecolor="0.7", label="low or not detected (below 0.5% a year)"),
                Patch(
                    facecolor="white",
                    edgecolor="0.7",
                    label="faded: districts filled by the model (no satellite footprint)",
                ),
                Patch(facecolor="#cfcfcf", label="no data"),
                Patch(facecolor="#4d4d4d", label="permanent water"),
                Patch(facecolor="#ececec", label="not shown (fails the rule)"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.16),
            fontsize=7,
            ncol=2,
            frameon=False,
        )
        fig.text(0.5, -0.02, CAPTION, ha="center", va="top", fontsize=7, wrap=True)
        fig.savefig(c.RESULTS / "outlook-assets" / f"floodchance_{iso}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(iso, "done", passing, flush=True)


if __name__ == "__main__":
    main()
