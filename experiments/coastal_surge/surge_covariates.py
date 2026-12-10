"""
Task 2026-12-08c, Part 2 (a) and (b): storm-surge covariates weighted by people in the Low Elevation Coastal Zone.

Step 1  annual maximum of the GTSM-ERA5 daily-maximum surge residual per output point (1981-2024); cached.
Step 2  each LECZ cell (30 arc-second, lecz_cells_v2) goes to the nearest GTSM point within DISTANCE_CAP_KM; cells
        farther away get no surge value and are reported as uncovered.
Step 3  per country-year and per ADM2 atom-year, weights are the LECZ population (GHS-POP epochs x zone fraction,
        linearly interpolated, as in lecz_population.py):
        surge_max_z          weighted mean over points of the point's annual maximum as a z-score of its own
                             1981-2023 record, then standardised within the country over 1981-2023.
        surge_exposed_share  share of LECZ population whose point's annual maximum is above that point's own 5-year
                             return level (empirical 80th percentile of its 1981-2023 annual maxima).
        Both are computed with 10 m weights (main) and 5 m weights (suffix _5m, sensitivity).
        lecz_covered_share is the share of LECZ people within the distance cap; has_lecz marks coastal places, so a
        zero is not read as a calm year (landlocked places get 0 and has_lecz = 0).
Outputs: data/processed/coastal_surge/surge_covariates_country_year.parquet, surge_covariates_adm2_year_<ISO>.parquet
Usage: pixi run python experiments/coastal_surge/surge_covariates.py
"""

import logging
import sys

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from scipy.spatial import cKDTree

from climate_risk.data.gadm import load_units_in_country
from climate_risk.data.gtsm import read_surge_archive

sys.path.insert(0, str(Path(__file__).parent))
from lecz_population import EPOCHS, ISOS, epoch_population

OUT = Path("data/processed/coastal_surge")
GTSM = Path("data/raw/covariates/gtsm")
YEARS = list(range(1981, 2025))
RECORD = list(range(1981, 2024))  # the model's years: reference record for z-scores and return levels
DISTANCE_CAP_KM = 50.0
EARTH_KM = 6371.0
log = logging.getLogger("surge_covariates")


def annual_maxima() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Annual maximum surge per station: array (years, stations), plus station longitude and latitude."""
    cache = OUT / "gtsm_annual_max.npz"
    if cache.exists():
        d = np.load(cache)
        return d["maxima"], d["lon"], d["lat"]
    rows, lon, lat = [], None, None
    for year in YEARS:
        da = read_surge_archive(GTSM / f"surge_dailymax_{year}.zip")
        if lon is None:
            lon, lat = da.station_x_coordinate.values, da.station_y_coordinate.values
        assert np.array_equal(lon, da.station_x_coordinate.values)
        rows.append(da.max("time", skipna=True).values)
        log.info("annual maximum %d", year)
    maxima = np.vstack(rows).astype(np.float32)
    np.savez_compressed(cache, maxima=maxima, lon=lon, lat=lat)
    return maxima, lon, lat


def unit_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lo, la = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def group_epoch_sums(codes: np.ndarray, n: int, weights: np.ndarray) -> np.ndarray:
    """Sum of ``weights`` (cells, epochs) within integer groups: (n, epochs)."""
    return np.column_stack([np.bincount(codes, weights=weights[:, j], minlength=n) for j in range(weights.shape[1])])


def covariates(
    units: pd.Series, station: np.ndarray, pop: np.ndarray, frac: np.ndarray, z: np.ndarray, exceed: np.ndarray
) -> pd.DataFrame:
    """
    Surge covariates per unit and year from cell assignments.

    ``units``: unit key per cell (NaN = outside every unit), ``station``: GTSM point per cell (-1 beyond the cap),
    ``frac``: zone fraction per cell, ``z`` and ``exceed``: (years, stations) arrays.
    """
    ok = units.notna().to_numpy()
    weights = pop[ok] * frac[ok, None]
    unit_codes, unit_names = pd.factorize(units[ok])
    near = station[ok] >= 0
    # all people in the zone, and the part within the distance cap
    total = group_epoch_sums(unit_codes, len(unit_names), weights)
    capped_codes = unit_codes[near] * 1_000_003 + station[ok][near]
    pair_codes, pair_names = pd.factorize(capped_codes)
    pair_sums = group_epoch_sums(pair_codes, len(pair_names), weights[near])
    pair_unit = pair_names // 1_000_003
    pair_station = pair_names % 1_000_003
    out = []
    for yi, year in enumerate(YEARS):
        w = np.array([np.interp(year, EPOCHS, row) for row in pair_sums])
        t = np.array([np.interp(year, EPOCHS, row) for row in total])
        covered = np.bincount(pair_unit, weights=w, minlength=len(unit_names))
        zsum = np.bincount(pair_unit, weights=w * z[yi, pair_station], minlength=len(unit_names))
        esum = np.bincount(pair_unit, weights=w * exceed[yi, pair_station], minlength=len(unit_names))
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(
                pd.DataFrame(
                    {
                        "unit": unit_names,
                        "year": year,
                        "lecz_people": t,
                        "covered": covered,
                        "z_raw": zsum / covered,
                        "exceed": esum / covered,
                    }
                )
            )
    return pd.concat(out, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    maxima, slon, slat = annual_maxima()
    log.info("%d years x %d points; %d missing values", *maxima.shape, int(np.isnan(maxima).sum()))
    record = maxima[[YEARS.index(y) for y in RECORD]]
    mean, sd = np.nanmean(record, axis=0), np.nanstd(record, axis=0, ddof=1)
    z = np.where(sd > 1e-6, (maxima - mean) / np.where(sd > 1e-6, sd, 1), 0.0)  # flat records: no signal
    rl5 = np.nanquantile(record, 0.8, axis=0)
    exceed = (maxima > rl5).astype(np.float32)
    log.info("points with a flat record: %d", int((sd <= 1e-6).sum()))

    cells = pd.read_parquet(OUT / "lecz_cells_v2.parquet", columns=["row", "col", "frac10", "frac5", "iso3"])
    cells["iso3"] = cells.iso3.replace({"ROM": "ROU", "TMP": "TLS", "ZAR": "COD"})
    frac10, frac5 = cells.frac10.fillna(0).to_numpy(), cells.frac5.fillna(0).to_numpy()
    pop = epoch_population(cells.assign(frac10=frac10))
    lon = -180 + (cells.col.to_numpy() + 0.5) / 120
    lat = 90 - (cells.row.to_numpy() + 0.5) / 120
    tree = cKDTree(unit_xyz(slon, slat))
    dist, idx = tree.query(unit_xyz(lon, lat), distance_upper_bound=DISTANCE_CAP_KM / EARTH_KM, workers=-1)
    station = np.where(np.isfinite(dist), idx, -1).astype(np.int64)
    log.info(
        "cells beyond %.0f km of a point: %.1f%% (people-weighted below)", DISTANCE_CAP_KM, 100 * (station < 0).mean()
    )

    def finish(table: pd.DataFrame, tag: str, key: str) -> pd.DataFrame:
        t = table.rename(
            columns={
                "unit": key,
                "lecz_people": f"lecz_people{tag}",
                "covered": f"covered{tag}",
                "z_raw": f"z_raw{tag}",
                "exceed": f"surge_exposed_share{tag}",
            }
        )
        return t

    def build(units: pd.Series, key: str, all_units: list[str] | None = None) -> pd.DataFrame:
        a = finish(covariates(units, station, pop, frac10, z, exceed), "", key)
        b = finish(covariates(units, station, pop, frac5, z, exceed), "_5m", key)
        t = a.merge(b, on=[key, "year"])
        if all_units is not None:  # every unit and year, landlocked ones included
            full = pd.MultiIndex.from_product([all_units, YEARS], names=[key, "year"]).to_frame(index=False)
            t = full.merge(t, how="left", on=[key, "year"])
        t["has_lecz"] = (t.lecz_people.fillna(0) > 0).astype(int)
        for tag in ("", "_5m"):
            t[f"lecz_covered_share{tag}"] = (t[f"covered{tag}"] / t[f"lecz_people{tag}"]).where(
                t[f"lecz_people{tag}"] > 0, 0.0
            )
            ref = t[t.year.isin(RECORD)].groupby(key)[f"z_raw{tag}"].agg(["mean", "std"])
            m, s_ = t[key].map(ref["mean"]), t[key].map(ref["std"])
            t[f"surge_max_z{tag}"] = ((t[f"z_raw{tag}"] - m) / s_.where(s_ > 1e-9)).fillna(0.0)
            t[f"surge_exposed_share{tag}"] = t[f"surge_exposed_share{tag}"].fillna(0.0)
            t = t.drop(columns=[f"z_raw{tag}", f"covered{tag}"])
        return t

    panel_iso = (
        pd.read_parquet("data/processed/covariates/global_country_year.parquet", columns=["ISO"]).ISO.unique().tolist()
    )
    country = build(cells.iso3, "ISO", sorted(set(panel_iso) | set(cells.iso3.dropna())))
    country.to_parquet(OUT / "surge_covariates_country_year.parquet")
    log.info("country-year table %s", country.shape)

    points = gpd.GeoDataFrame({"i": np.arange(len(cells))}, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    for iso in ISOS:
        units = load_units_in_country(iso, 2, Path("data"))
        gid = "gid" if "gid" in units.columns else [c for c in units.columns if c.upper().startswith("GID")][0]
        units = units[[gid, "geometry"]].to_crs("EPSG:4326")
        joined = gpd.sjoin(points, units, how="inner", predicate="within")
        joined = joined[~joined.i.duplicated()]
        key = pd.Series(np.nan, index=np.arange(len(cells)), dtype=object)
        key.loc[joined.i.to_numpy()] = joined[gid].to_numpy()
        table = build(key, "gid", units[gid].tolist())
        table.insert(1, "ISO", iso)
        table.to_parquet(OUT / f"surge_covariates_adm2_year_{iso}.parquet")
        log.info("%s atoms %d, with LECZ %d", iso, units.shape[0], int(table[table.year == 2015].has_lecz.sum()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
