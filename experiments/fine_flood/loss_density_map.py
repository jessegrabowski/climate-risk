"""
Absolute expected flood-loss density, US$ per km2 per year, LAO / KHM / VNM / THA (9 Dec 2026).

density(pixel) = national flood total x district share (population key) x pixel share / pixel area. The national total is the current main
spec (``district_loss_national.csv``, flood total median); baseline 2023 and SSP2-4.5 2041-2060 (weather change only, 2023 population, income
and recording held fixed). One log colour scale for all eight panels. Pixel share = ``loss_share_in_district`` from ``pixel_exposure.py``
(1 km people x HAND index), so a pixel carries no population detail finer than 1 km. The total is the swappable input: rerun
``district_tables.py [totals.csv]`` then this script. Surge damage stays in the storm share (not included here); the storm-surge model is not shown.

Usage: ``systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/loss_density_map.py``
Output: results/2026-12-08-fine-flood/loss_density_map.png, loss_density_summary.csv
"""

import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk.data.gadm import load_units_in_country

OUT = Path("data/processed/fine_flood")
CASES = {"baseline_2023": "baseline 2023", "central_ssp245_2041_60": "SSP2-4.5, 2041-2060"}
ISOS = ("LAO", "KHM", "VNM", "THA")
VMIN, VMAX = 1.0, 1e5  # US$ per km2 per year


def shrink(a, f=3, how="mean"):
    """Block-reduce a 2-D array by factor f for drawing (the figure has far fewer pixels than the 250 m grid)."""
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    b = a[:ny, :nx].reshape(ny // f, f, nx // f, f).astype("float32")
    if how == "max":
        return np.nanmax(b, axis=(1, 3)) if np.isfinite(b).any() else b[:, 0, :, 0]
    with np.errstate(all="ignore"):
        return np.nanmean(b, axis=(1, 3))


def main() -> None:
    nat = pd.read_csv(c.RESULTS / "district_loss_national.csv")
    shares = pd.read_csv(c.RESULTS / "district_shares.csv").set_index("gid")
    fig, axes = plt.subplots(2, 4, figsize=(18, 11))
    summary = []
    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_under("#f2f2f2")
    img = None
    for j, iso in enumerate(ISOS):
        e = np.load(OUT / f"pixel_exposure_{iso.lower()}.npz")
        district, share = e["district"], e["loss_share_in_district"]
        ox, oy = e["origin"]
        shape = district.shape
        adm2 = load_units_in_country(iso, 2, c.CACHE)
        dshare = np.concatenate([[0.0], shares["pop_share"].reindex(adm2["gid"].to_numpy()).to_numpy()])
        lat = oy - (np.arange(shape[0]) + 0.5) * c.STEP
        area = ((c.STEP * 111.32) ** 2 * np.cos(np.radians(lat))).astype("float32")[:, None]
        base = (dshare[district] * share / area).astype("float32")  # share of national total per km2
        base[district == 0] = np.nan
        extent = (ox, ox + shape[1] * c.STEP, oy - shape[0] * c.STEP, oy)
        for i, (case, label) in enumerate(CASES.items()):
            total = float(nat[(nat.ISO == iso) & (nat.case == case)].flood_total_median_musd.iloc[0]) * 1e6
            dens = shrink(base * total)
            ax = axes[i, j]
            img = ax.imshow(dens, cmap=cmap, norm=LogNorm(vmin=VMIN, vmax=VMAX), extent=extent, interpolation="nearest")
            ax.set_title(f"{iso}: {label}\nnational flood total US$ {total / 1e6:,.0f} million per year", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            v = dens[np.isfinite(dens)]
            summary.append(
                dict(
                    ISO=iso,
                    case=case,
                    flood_total_musd=total / 1e6,
                    median_usd_km2=float(np.median(v[v > 0])),
                    p99_usd_km2=float(np.quantile(v, 0.99)),
                    max_usd_km2=float(v.max()),
                    share_pixels_below_scale=float((v < VMIN).mean()),
                )
            )
        print(iso, "done", flush=True)
    cb = fig.colorbar(img, ax=axes, shrink=0.5, extend="both", pad=0.01)
    cb.set_label("expected flood loss, US$ per km2 per year (log scale, same on all panels)")
    fig.suptitle(
        "Expected annual flood loss density, 250 m: national flood total x district population share x pixel share\n"
        "Current main model, weather change only (2023 population, income and recording fixed). Surge damage is in the storm share, not shown. "
        "People: 1 km grid. Vietnam delta/coastal terrain weak (AUC about 0.65).",
        fontsize=10,
    )
    fig.savefig(c.RESULTS / "loss_density_map.png", dpi=110, bbox_inches="tight")
    pd.DataFrame(summary).to_csv(c.RESULTS / "loss_density_summary.csv", index=False)


if __name__ == "__main__":
    main()
