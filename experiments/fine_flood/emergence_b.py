"""
Emergence test B (task 9 Dec b, part 3): how uneven is the projected change in rx5day across districts? South-East Asia.

Per ADM2 district (the district model's 4,400 atoms) and per CMIP6 model, scenario (SSP1-2.6, SSP2-4.5, SSP5-8.5) and window
(2041-2060, 2081-2100): the relative change in mean annual rx5day against 1995-2014, read from the model's native grid by
bilinear interpolation at the district's representative point (``data/raw/covariates/cmip6_rx5day/*.bin``, one member per
model). Delta method on ERA5, as in ``experiments/cmip6/country_deltas.py`` and the space-time model's z-score:
    dz = ERA5 district mean (1990-2023) x relative change / ERA5 district SD (1990-2023)
with the ERA5 mean and SD of the district's annual rx5day (population-weighted, ``atom_year_table``).

Reported per country, scenario and window: SD and 10-90 range of the models' median dz across districts; the country value
(population-weighted mean of the district medians) and its 10-90 range across models (W); the share of districts whose median
dz differs from the country value by more than W; the number of distinct native grid cells the country's districts fall into
(median over models, and range). Decision rule, fixed in advance: "spatially varied" in a country only if at least 20% of its
districts differ from the country value by more than the 10-90 model spread W; otherwise between-district emergence from rain
is not supported there.

Usage: ``pixi run python experiments/fine_flood/emergence_b.py``
Output: data/processed/fine_flood/cmip6_rx5day_district_dz.parquet (per district and model), results/2026-12-08-fine-flood/
emergence-b-district-field.csv (per district: median, 10th and 90th percentile over models) and emergence-b-countries.csv
"""

import sys
import tempfile
import zipfile

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "experiments/spatial_hazard")

import space_time as st

from climate_risk.config.registry import load_place, resolve_isos
from climate_risk.data import cmip6
from climate_risk.data.resample import atom_year_table

OUT = Path("data/processed/fine_flood")
RES = Path("results/2026-12-08-fine-flood")
HISTORICAL = (1995, 2014)
WINDOWS = {"2041-2060": (2041, 2060), "2081-2100": (2081, 2100)}
SCENARIOS = ("ssp126", "ssp245", "ssp585")
SHARE_RULE = 0.20


def era5_mean_sd(atoms: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SD of each district's annual rx5day (ERA5, population-weighted), 1990-2023."""
    table = atom_year_table(
        atoms.geometry, atoms["gid"], st.YEARS, st.GLOBAL, cache_dir=st.CACHE, sources=["era5_daily"]
    )
    values = table.pivot(index="atom_id", columns="year", values="rx5day_popmean").reindex(atoms["gid"]).to_numpy()
    return np.nanmean(values, axis=1), np.nanstd(values, axis=1, ddof=1)


def point_series(field: xr.DataArray, lat: np.ndarray, lon: np.ndarray, years: range) -> tuple[np.ndarray, np.ndarray]:
    """Annual rx5day at the points (years, points) and the native-cell index of each point."""
    sub = field.sel(year=[y for y in years if y in set(field["year"].to_numpy().tolist())])
    sub = sub.sel(longitude=slice(lon.min() - 6, lon.max() + 6), latitude=slice(lat.min() - 6, lat.max() + 6))
    values = sub.interp(
        latitude=xr.DataArray(lat, dims="pt"), longitude=xr.DataArray(lon, dims="pt"), kwargs={"fill_value": np.nan}
    )
    lats, lons = sub["latitude"].to_numpy(), sub["longitude"].to_numpy()
    cell = np.abs(lats[:, None] - lat[None, :]).argmin(axis=0) * len(lons) + np.abs(
        lons[:, None] - lon[None, :]
    ).argmin(axis=0)
    return values.to_numpy(), cell


def main() -> None:
    isos = tuple(resolve_isos(load_place("sea")))
    geo = st.build_geography(isos)
    atoms = geo["atoms"].reset_index(drop=True)
    points = atoms.representative_point()
    lat, lon = points.y.to_numpy(), points.x.to_numpy()
    era_mean, era_sd = era5_mean_sd(atoms)
    pop = pd.read_parquet(OUT / "sea_atoms_pop.parquet")["pop2020"].to_numpy()

    series: dict[tuple[str, str], dict] = {}
    needed = set(range(HISTORICAL[0], HISTORICAL[1] + 1))
    for first, last in WINDOWS.values():
        needed |= set(range(first, last + 1))
    for archive in sorted(cmip6.raw_directory(st.CACHE).glob("*.bin")):
        with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as scratch:
            for member in bundle.namelist():
                if not member.endswith(".nc"):
                    continue
                model, experiment = cmip6.split_name(Path(member).name)
                if experiment not in ("historical", *SCENARIOS) or (model, experiment) in series:
                    continue
                bundle.extract(member, scratch)
                field = cmip6.read_rx5day(Path(scratch) / member)
                values, cell = point_series(field, lat, lon, sorted(needed))
                series[(model, experiment)] = {
                    "years": np.array([y for y in sorted(needed) if y in set(field["year"].to_numpy().tolist())]),
                    "values": values,
                    "cell": cell,
                }
                print(archive.name, model, experiment, flush=True)

    rows = []
    for (model, experiment), s in series.items():
        if experiment == "historical" or (model, "historical") not in series:
            continue
        h = series[(model, "historical")]
        hist = h["values"][(h["years"] >= HISTORICAL[0]) & (h["years"] <= HISTORICAL[1])].mean(axis=0)
        for window, (first, last) in WINDOWS.items():
            mask = (s["years"] >= first) & (s["years"] <= last)
            if mask.sum() < 15:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = s["values"][mask].mean(axis=0) / hist - 1
            rows.append(
                pd.DataFrame(
                    {
                        "gid": atoms["gid"],
                        "iso": atoms["iso"],
                        "model": model,
                        "scenario": experiment,
                        "window": window,
                        "rel_change": rel,
                        "dz": era_mean * rel / era_sd,
                        "cell": s["cell"],
                    }
                )
            )
    table = pd.concat(rows, ignore_index=True)
    table.to_parquet(OUT / "cmip6_rx5day_district_dz.parquet")
    print("models", table["model"].nunique(), "rows", len(table), flush=True)

    field = (
        table.groupby(["gid", "iso", "scenario", "window"])["dz"]
        .agg(dz_median="median", dz_p10=lambda v: v.quantile(0.1), dz_p90=lambda v: v.quantile(0.9), models="count")
        .reset_index()
    )
    field.to_csv(RES / "emergence-b-district-field.csv", index=False)

    pop_by_gid = pd.Series(pop, index=atoms["gid"])
    out = []
    for iso in isos:
        sub = table[table["iso"] == iso]
        for (scenario, window), block in sub.groupby(["scenario", "window"]):
            wide = block.pivot(index="gid", columns="model", values="dz")
            w = pop_by_gid.reindex(wide.index).to_numpy()
            ok = np.isfinite(wide.to_numpy()).all(axis=1) & (w > 0)
            wide, w = wide[ok], w[ok]
            country_by_model = (wide.to_numpy() * w[:, None]).sum(axis=0) / w.sum()  # population-weighted, per model
            country_value = float(np.median(country_by_model))
            spread = float(np.quantile(country_by_model, 0.9) - np.quantile(country_by_model, 0.1))
            district_median = wide.median(axis=1).to_numpy()
            differs = np.abs(district_median - country_value) > spread
            cells = block.groupby("model")["cell"].nunique()
            out.append(
                {
                    "ISO": iso,
                    "scenario": scenario,
                    "window": window,
                    "districts": int(ok.sum()),
                    "models": wide.shape[1],
                    "country_dz_median": country_value,
                    "model_spread_p90_minus_p10": spread,
                    "district_dz_sd": float(district_median.std(ddof=1)),
                    "district_dz_p10": float(np.quantile(district_median, 0.1)),
                    "district_dz_p90": float(np.quantile(district_median, 0.9)),
                    "share_districts_differ_more_than_spread": float(differs.mean()),
                    "share_differ_more_than_half_spread": float(
                        (np.abs(district_median - country_value) > spread / 2).mean()
                    ),
                    "cells_median": float(cells.median()),
                    "cells_min": int(cells.min()),
                    "cells_max": int(cells.max()),
                    "spatially_varied": bool(differs.mean() >= SHARE_RULE),
                }
            )
    result = pd.DataFrame(out)
    result.to_csv(RES / "emergence-b-countries.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print(result[result["scenario"] == "ssp245"].to_string(index=False))


if __name__ == "__main__":
    main()
