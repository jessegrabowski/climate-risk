"""
Map where the flood-only fit with the finer field puts higher or lower flood rates. Nothing is refitted.

Three district (ADM2) maps from the saved posterior, each compared with the area-weighted regional average:

    1. the smooth field alone
    2. the district's long-run flood rate per square km: country offset + field + province and district offsets +
       river distance + the district's average cyclone exposure (rx5day is z-scored within district, so it averages 0;
       the year effect is the same everywhere and cancels)
    3. the probability that the rate in (2) is above the regional average

The map uses GADM boundaries (non-commercial; redistribution needs permission), so the image is not committed.

Usage: ``pixi run python experiments/spatial_hazard/flood_map.py``
"""

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from space_time_v2 import CACHE, PLACE, RESULTS, build_geography, tc_share

from climate_risk.config.registry import load_place, resolve_isos

FIT = CACHE / "idata" / "spatial_v2_M5_flood_c12_m100.nc"
# Two hues with a neutral grey midpoint: brown below the regional average, blue above it.
COLOURS = LinearSegmentedColormap.from_list("below_above", ["#8a4b0f", "#d9954a", "#f0efec", "#5598e7", "#0d366b"])
LIMIT = 8.0  # ratios beyond 1/8 and 8 are drawn in the end colours


def main() -> None:
    geo = build_geography(tuple(resolve_isos(load_place(PLACE))))
    atoms = geo["atoms"].reset_index(drop=True)
    area = atoms["area_km2"].to_numpy()
    country = pd.factorize(atoms["iso"], sort=True)[0]
    posterior = xr.open_dataset(FIT, group="posterior")

    def draws(name: str) -> np.ndarray:
        values = posterior[name].to_numpy()
        return values.reshape(values.shape[0] * values.shape[1], -1)

    field = draws("field")
    offsets = draws("country_offset_sd") * draws("country_offset_standard")
    place = field + offsets[:, country]
    for level in ("ADM1", "ADM2"):
        place = place + (draws(f"{level}_offset_sd") * draws(f"{level}_offset_standard"))[:, geo["unit_of_atom"][level]]
    place = place + draws("river_slope") * geo["river_z"][None, :]
    place = place + draws("tc_share_34kt_slope") * tc_share(geo).mean(axis=1)[None, :]

    def against_average(log_values: np.ndarray) -> np.ndarray:
        values = np.exp(log_values)
        return values / (values @ area / area.sum())[:, None]

    smooth = np.median(against_average(field), axis=0)
    ratio = against_average(place)
    district = np.median(ratio, axis=0)
    above = (ratio > 1).mean(axis=0)

    atoms = atoms.assign(smooth=smooth, district=district, above=above)
    countries = atoms[["iso", "geometry"]].dissolve("iso")
    atoms.geometry = atoms.geometry.simplify(0.02)
    countries.geometry = countries.geometry.simplify(0.02)

    figure, axes = plt.subplots(1, 3, figsize=(19, 7.2), constrained_layout=True)
    log_norm = LogNorm(1 / LIMIT, LIMIT)
    panels = [
        ("smooth", log_norm, "1. Smooth field alone\n(times the regional average)"),
        ("district", log_norm, "2. District flood rate per km²\n(times the regional average)"),
        ("above", Normalize(0, 1), "3. How sure: probability that the district\nrate is above the regional average"),
    ]
    for axis, (column, norm, title) in zip(axes, panels, strict=True):
        atoms.plot(column=column, ax=axis, cmap=COLOURS, norm=norm, linewidth=0)
        countries.boundary.plot(ax=axis, color="#3d3d3a", linewidth=0.5)
        axis.set_title(title, fontsize=12)
        axis.set_axis_off()
        bar = figure.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=COLOURS), ax=axis, orientation="horizontal", shrink=0.8, pad=0.02
        )
        if column == "above":
            bar.set_ticks([0, 0.25, 0.5, 0.75, 1])
        else:
            ticks = [1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8]
            bar.set_ticks(ticks, labels=["≤1/8", "1/4", "1/2", "1", "2", "4", "≥8"])
            bar.minorticks_off()
    figure.suptitle(
        "Recorded floods and wet landslides, 1990-2023: modelled event rate by district (posterior median)\n"
        "Rate of events per km², not flooded area or depth. Brown = below average, blue = above.",
        fontsize=13,
    )
    figure.savefig(RESULTS / "flood_map.png", dpi=170)

    table = pd.DataFrame(atoms[["iso", "gid", "area_km2", "smooth", "district", "above"]])
    quantiles = [0, 0.05, 0.5, 0.95, 1]
    print(table[["smooth", "district", "above"]].quantile(quantiles).round(3).to_string())
    print("share of districts with probability > 0.945:", round(float((above > 0.945).mean()), 3))
    print("share of districts with probability < 0.055:", round(float((above < 0.055).mean()), 3))
    print(table.groupby("iso")[["district", "above"]].median().round(2).to_string())
    print("recorded_rate posterior mean:", float(posterior["recorded_rate"].mean()))


if __name__ == "__main__":
    main()
