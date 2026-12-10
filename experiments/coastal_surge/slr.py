"""
Task 2026-12-08c, Part 5: sea-level rise in the scenario dial, as the covariate ln_pop_below_water (term c).

Data: IPCC AR6 regional relative sea-level projections, Garner et al. (2021), version 20210809, Zenodo
10.5281/zenodo.5914710 (CC BY 4.0), "total" confidence files (relative sea level, so vertical land motion is included).
Medium confidence is the main variant (median); low confidence (95th percentile) is the high-end sensitivity. The values
are metres relative to 1995-2014; the rise used is the value in the target year minus the value of 2023 (interpolated
between 2020 and 2030), because the dial's "today" is 2023. The GTSM water levels already have a fixed mean sea level,
so rise since 1995-2014 up to 2023 is in neither. The AR6 point nearest to each GTSM point is used.

For every case and each of the observed weather years 1981-2023 the country's people below water are recomputed with the
year's annual-maximum still-water level (tide + surge held at observed climate) plus the local rise, at **2023
population** (later population changes are applied by the scenario code), then ln(1 + people).

Output: ``data/processed/coastal_surge/part5_pbw_cases.parquet`` (case, ISO, year, ln_pop_below_water, people,
over10_share) and ``part5_rise_by_case.csv`` (population-weighted mean rise per country and case).
"""

import functools
import logging
import sys
import zipfile

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from lecz import LEVEL_THRESHOLDS, nm
from lecz_population import EPOCHS
from pop_below_water import LEVELS, annual_max_water_level, flooded_share
from surge_covariates import DISTANCE_CAP_KM, EARTH_KM, OUT, YEARS, annual_maxima, unit_xyz

log = logging.getLogger("slr")
AR6 = Path("data/raw/coastal_surge/ar6")
BASE = "ar6-regional-confidence/regional/confidence_output_files"
SEA = ["MMR", "THA", "LAO", "KHM", "VNM", "IDN", "MYS", "PHL", "TLS"]
COUNTRIES = [*SEA, "CRI"]
NOW = 2023
WEATHER_YEARS = [y for y in YEARS if y <= NOW]


def case_table() -> dict[str, tuple[str, str, float, int]]:
    """case name -> (confidence, AR6 scenario folder, quantile, year); the names are those of the scenario code."""
    cases: dict[str, tuple[str, str, float, int]] = {"today (2023)": ("medium", "ssp245", 0.5, NOW)}
    for ssp, folder in ((1, "ssp126"), (2, "ssp245"), (5, "ssp585")):
        for year in (2030, 2050, 2100):
            cases[f"SSP{ssp} {year}"] = ("medium", folder, 0.5, year)  # curve mode (fiscal/curves.py)
        cases[f"{folder} 2041-2060"] = ("medium", folder, 0.5, 2050)  # table mode: window centre
        cases[f"{folder} 2081-2100"] = ("medium", folder, 0.5, 2090)
    for level in (1.5, 2.0, 3.0, 4.0):  # warming levels: AR6 temperature-limit projection, value of 2100
        cases[f"{level} C"] = ("medium", f"tlim{level:.1f}win0.25", 0.5, 2100)
    for ssp, folder in ((2, "ssp245"), (5, "ssp585")):  # high-end sensitivity: low confidence, 95th percentile
        for year in (2050, 2100):
            cases[f"HIGH SSP{ssp} {year}"] = ("low", folder, 0.95, year)
    return cases


@functools.cache
def ar6_series(confidence: str, folder: str, quantile: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """lon, lat of the AR6 points, the years, and metres (years, points) at ``quantile``."""
    name = f"{BASE}/{confidence}_confidence/{folder}/total_{folder}_{confidence}_confidence_values.nc"
    path = AR6 / name
    if not path.exists():
        with zipfile.ZipFile(AR6 / "ar6-regional-confidence.zip") as z:
            z.extract(name, AR6)
    with xr.open_dataset(path) as ds:
        values = ds["sea_level_change"].sel(quantiles=quantile).transpose("years", "locations").to_numpy() / 1000.0
        return ds["lon"].to_numpy(), ds["lat"].to_numpy(), ds["years"].to_numpy(), values


def rise_at(years: np.ndarray, values: np.ndarray, year: float) -> np.ndarray:
    """Linear interpolation in time at ``year`` for every point (decadal data)."""
    upper = int(np.clip(np.searchsorted(years, year), 1, len(years) - 1))
    lower = upper - 1
    t = (year - years[lower]) / (years[upper] - years[lower])
    return values[lower] * (1 - t) + values[upper] * t


def station_rise(case: tuple[str, str, float, int], slon: np.ndarray, slat: np.ndarray) -> np.ndarray:
    """Rise from 2023 to the case's year at each GTSM point, metres, from the nearest AR6 point."""
    confidence, folder, quantile, year = case
    lon, lat, years, values = ar6_series(confidence, folder, quantile)
    ok = np.isfinite(values).all(axis=0)
    _, nearest = cKDTree(unit_xyz(lon[ok], lat[ok])).query(unit_xyz(slon, slat))
    delta = rise_at(years, values[:, ok], year) - rise_at(years, values[:, ok], NOW)
    return delta[nearest]


def main() -> None:
    water = annual_max_water_level()
    _, slon, slat = annual_maxima()
    path = OUT / "lecz_cells_levels.parquet"
    iso = pd.read_parquet(path, columns=["iso3"]).iso3.replace({"ROM": "ROU", "TMP": "TLS", "ZAR": "COD"})
    inside = np.flatnonzero(iso.isin(COUNTRIES).to_numpy())
    rowcol = pd.read_parquet(path, columns=["row", "col"]).iloc[inside]
    lon = -180 + (rowcol.col.to_numpy() + 0.5) / 120
    lat = 90 - (rowcol.row.to_numpy() + 0.5) / 120
    dist, idx = cKDTree(unit_xyz(slon, slat)).query(
        unit_xyz(lon, lat), distance_upper_bound=DISTANCE_CAP_KM / EARTH_KM, workers=-1
    )
    near = np.isfinite(dist)
    keep = inside[near]
    st = idx[near].astype(np.int64)
    levels_frac = np.column_stack(
        [
            pd.read_parquet(path, columns=[f"frac{nm(t)}"]).iloc[:, 0].to_numpy(dtype=np.float32)[keep]
            for t in LEVEL_THRESHOLDS
        ]
    )
    levels_frac = np.nan_to_num(levels_frac)
    codes, names = pd.factorize(iso.iloc[keep])
    del dist, idx, lon, lat, rowcol, iso
    memmap = np.load(OUT / "lecz_cells_levels_pop_epochs.npy", mmap_mode="r")
    hi = min(int(np.searchsorted(EPOCHS, NOW, side="left")), len(EPOCHS) - 1)
    lo = max(hi - 1, 0)
    t = 0.0 if hi == lo else (NOW - EPOCHS[lo]) / (EPOCHS[hi] - EPOCHS[lo])
    people = (np.asarray(memmap[keep, lo]) * (1 - t) + np.asarray(memmap[keep, hi]) * t).astype(np.float64)
    log.info("%d cells in %s", len(keep), COUNTRIES)
    rows, rises = [], []
    for case_name, spec in case_table().items():
        rise = station_rise(spec, slon, slat)
        delta = rise[st]
        for yi, year in enumerate(YEARS):
            if year > NOW:
                continue
            level = water[yi, st].astype(np.float64) + delta
            below = np.bincount(codes, weights=people * flooded_share(levels_frac, level), minlength=len(names))
            over = np.bincount(codes, weights=people * (level > LEVELS[-1]), minlength=len(names))
            total = np.bincount(codes, weights=people, minlength=len(names))
            rows += [
                {
                    "case": case_name,
                    "ISO": str(n),
                    "year": year,
                    "ln_pop_below_water": float(np.log1p(below[k])),
                    "people": float(below[k]),
                    "over10_share": float(over[k] / max(total[k], 1e-9)),
                }
                for k, n in enumerate(names)
            ]
        mean_rise = np.bincount(codes, weights=people * delta, minlength=len(names)) / np.bincount(
            codes, weights=people, minlength=len(names)
        )
        rises += [
            {"case": case_name, "ISO": str(n), "mean_rise_m_from_2023": float(mean_rise[k])}
            for k, n in enumerate(names)
        ]
        log.info("%s done", case_name)
    pd.DataFrame(rows).to_parquet(OUT / "part5_pbw_cases.parquet")
    pd.DataFrame(rises).to_csv(Path("results/2026-12-08c-coastal-surge") / "part5_rise_by_case.csv", index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
