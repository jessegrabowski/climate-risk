"""
Four-country pixel pattern and maps: LAO, KHM, VNM, THA (9 Dec 2026). Shares only; no money (the national total stays a separate input, see
``district_tables.py``).

Pixel pattern: inside each district, a pixel's weight is exp(b * z) with z the standardised log(1 + HAND) (Laos mean and SD) and b the Laos
HAND-only coefficient, so low ground gets more weight. The index saved is weight / mean weight in the district (mean 1); the share of the
district's hazard weight is index / number of usable pixels. One rule for all four countries: HAND only, because outside Laos it scores as well
as or better than the full model (transfer test), and it is the only terrain rule allowed in the Vietnamese delta/coastal districts (where the
coastal layer and the river term failed). District shares are the population key (``district_shares.csv``). Exposure (people or assets per
pixel) is the next factor and is not applied here.

Weak parts, shown on the maps: Vietnam's delta/coastal districts (within-district AUC about 0.65) and, less so, the Chao Phraya plain
(0.71). Reference AUC: LAO 0.75-0.81, KHM 0.72, THA 0.79, VNM upland 0.91.
Usage: ``systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 pixi run python experiments/fine_flood/four_country_map.py``
Output: data/processed/fine_flood/pixel_index_<iso>.npz (district id, index, origin), results/2026-12-08-fine-flood/pixel_map_<ISO>.png
"""

import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import model as m
import transfer_test as t

from climate_risk.data.gadm import load_units_in_country

OUT = Path("data/processed/fine_flood")
AUC_NOTE = {
    "LAO": "terrain ranking within districts: AUC 0.75-0.81 (fitted here)",
    "KHM": "AUC about 0.72 (Laos coefficients, held-out floods)",
    "THA": "AUC about 0.79 (Chao Phraya plain 0.71)",
    "VNM": "AUC 0.91 upland; delta/coastal (outlined) only about 0.65: weak",
}


def main() -> None:
    beta = t.laos_reference()[0]["hand_only"][0]
    stats = m.load()[3]
    mean, sd = stats["hand"]
    print(
        "Laos HAND coefficient",
        round(float(beta), 3),
        "mean",
        round(float(mean), 3),
        "sd",
        round(float(sd), 3),
        flush=True,
    )
    delta_numbers = set(
        pl.read_parquet(OUT / "vnm_district_class.parquet").filter(pl.col("delta_coastal"))["n"].to_list()
    )
    for iso in ("LAO", "KHM", "VNM", "THA"):
        z = np.load(OUT / ("laos_terrain_250m.npz" if iso == "LAO" else f"{iso.lower()}_terrain_250m.npz"))
        ox, oy = z["origin"]
        hand = z["hand_m"]
        shape = hand.shape
        transform = rasterio.Affine(c.STEP, 0, ox, 0, -c.STEP, oy)
        adm1, adm2 = load_units_in_country(iso, 1, c.CACHE), load_units_in_country(iso, 2, c.CACHE)
        inside = c.mask_of([adm1.geometry.union_all()], transform, shape)
        district = np.zeros(shape, dtype="int16")
        for number, geometry in enumerate(adm2.geometry, 1):
            district[c.mask_of([geometry], transform, shape) & (district == 0)] = number
        usable = inside & (district > 0) & np.isfinite(hand)
        zscore = (np.log1p(np.clip(np.where(usable, hand, np.nan), 0, None)) - mean) / sd
        weight = np.where(usable, np.exp(beta * zscore), 0.0)
        total = np.bincount(district[usable], weights=weight[usable], minlength=len(adm2) + 1)
        count = np.bincount(district[usable], minlength=len(adm2) + 1)
        index = np.where(usable, weight / np.maximum(total[district], 1e-300) * count[district], np.nan).astype(
            "float32"
        )
        np.savez_compressed(
            OUT / f"pixel_index_{iso.lower()}.npz",
            district=district,
            index=index,
            origin=np.array([ox, oy]),
            step=c.STEP,
        )
        spread = np.nanpercentile(index[usable][::50], [5, 50, 95])
        print(
            iso,
            "usable pixels",
            int(usable.sum()),
            "districts with pixels",
            int((count > 0).sum()),
            "index 5/50/95 pct",
            np.round(spread, 2),
            flush=True,
        )

        step = 4
        view = np.log2(index[::step, ::step])
        extent = (ox, ox + shape[1] * c.STEP, oy - shape[0] * c.STEP, oy)
        fig, ax = plt.subplots(figsize=(6.5, 7.5))
        image = ax.imshow(view, extent=extent, cmap="RdYlBu_r", vmin=-2, vmax=2, interpolation="nearest")
        adm2.boundary.plot(ax=ax, color="0.35", linewidth=0.15)
        if iso == "VNM":
            weak = [i for i, _ in enumerate(adm2.geometry, 1) if i in delta_numbers]
            adm2.iloc[[i - 1 for i in weak]].boundary.plot(ax=ax, color="black", linewidth=0.5)
        ax.set_xlim(ox, ox + shape[1] * c.STEP)
        ax.set_ylim(oy - shape[0] * c.STEP, oy)
        cbar = fig.colorbar(image, ax=ax, shrink=0.6)
        cbar.set_label("log2 of relative flood weight within the district (terrain, HAND only)")
        ax.set_title(
            f"{iso}: where inside each district the flood weight sits (shares only, no money)\n{AUC_NOTE[iso]}",
            fontsize=8,
        )
        ax.set_axis_off()
        fig.savefig(c.RESULTS / f"pixel_map_{iso}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        del hand, zscore, weight, index, view


if __name__ == "__main__":
    main()
