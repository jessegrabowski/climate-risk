"""
Annual flood-chance maps (satellite record x terrain, v2; JRC river hazard) for North Africa and Iberia, one panel per country from all its units
(10 Dec 2026). Same colour scale and legend as ``abs_prob_v2_maps.py``. Libya and the Azores have no footprints: no satellite layer (shown as no data).
Output: results/2026-12-08-fine-flood/abs2-map-nafr.png
Usage: ``systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/abs_prob_maps_nafr.py``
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

SAT = (
    sys.argv[1] if len(sys.argv) > 1 else "_nafr"
)  # tag of the satellite-chance files; "_nafr_gsw" = refit with the surface-water mask (10 Dec)
OUT = Path("data/processed/fine_flood")
COUNTRIES = {
    "MAR": ["MAR"],
    "TUN": ["TUN"],
    "ESP": ["ESP_MAIN", "ESP_CAN"],
    "PRT": ["PRT_MAIN", "PRT_MAD"],
    "EGY": ["EGY"],
    "DZA": ["DZA_W", "DZA_E"],
    "SDN": ["SDN_N", "SDN_S"],
}
VMIN, VMAX = 1e-3, 0.5


def main() -> None:
    fig, axes = plt.subplots(2, len(COUNTRIES), figsize=(4.2 * len(COUNTRIES), 9))
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_under("#f4f4f4")
    img = None
    for j, (iso, units) in enumerate(COUNTRIES.items()):
        xs, ys = [], []
        for layer, ax in (("sat", axes[0, j]), ("jrc", axes[1, j])):
            for u in units:
                z = np.load(OUT / f"flood_probability_v2_{u.lower()}{SAT}.npz")
                ox, oy = z["origin"]
                ny, nx = z["p_median"].shape
                ext = (ox, ox + nx * c.STEP, oy - ny * c.STEP, oy)
                p = (
                    shrink(z["p_median"])
                    if layer == "sat"
                    else shrink(np.load(OUT / f"jrc_probability_{u.lower()}_nafr.npz")["p_jrc"])
                )
                img = ax.imshow(p, cmap=cmap, norm=LogNorm(vmin=VMIN, vmax=VMAX), extent=ext, interpolation="nearest")
                if layer == "sat":
                    st = shrink(z["status"].astype("float32"), how="max")
                    gr = shrink(z["persistent_or_permanent"].astype("float32"), how="max") > 0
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
                xs += [ext[0], ext[1]]
                ys += [ext[2], ext[3]]
            ax.set_xlim(min(xs), max(xs))
            ax.set_ylim(min(ys), max(ys))
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0, j].set_title(f"{iso}: satellite record x terrain (v2)", fontsize=9)
        axes[1, j].set_title(f"{iso}: JRC river flood hazard", fontsize=9)
    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(facecolor="#cfcfcf", label="no data (no footprint observes it)"),
            Patch(facecolor="#4d4d4d", label="permanent water / salt flat or ephemeral lake (masked)"),
            Patch(facecolor="#f4f4f4", edgecolor="0.6", label="below 0.1% per year"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=8,
    )
    cb = fig.colorbar(img, ax=axes, shrink=0.4, extend="both", pad=0.01)
    cb.set_label("chance per year of being under water in a flood (log scale, same on every panel)")
    cb.set_ticks([1e-3, 1e-2, 1e-1, 0.5])
    cb.set_ticklabels(["0.1%", "1%", "10%", "50%"])
    fig.suptitle(
        "North Africa and Iberia: annual flood chance at 250 m, HISTORICAL HAZARD layers, not a loss map. Arid region: flash and pluvial floods dominate and are missed by satellite and JRC alike. "
        "Egypt's Nile is managed; Sudan is large and Sahelian; Spain and Portugal are high-income with dams. Few satellite events per country (1 to 15): faded = districts filled by the pooled model "
        "(where it passed its check), grey = no data, dark grey = permanent water. Libya and the Azores: no footprints, not drawn.",
        fontsize=8,
    )
    fig.savefig(c.RESULTS / f"abs2-map{SAT}.png", dpi=100, bbox_inches="tight")


if __name__ == "__main__":
    main()
