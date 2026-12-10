"""
Task 2026-12-08c, Part 2 (c): LECZ people living below the year's highest still-water level ("bathtub with connectivity").

* Water level: annual maximum of the GTSM-ERA5 daily-maximum total water level (tide + surge + mean sea level) at each
  point, metres above GTSM mean sea level, 1981-2024.
* Elevation: the 90 m Copernicus DEM (EGM2008 heights). A pixel is flooded at level L if the sea reaches it through land
  at or below L (``lecz.py levels``: share of each 30 arc-second cell's land that is sea-connected at 11 levels
  0.5-10 m; linear in between, 0 at 0 m, capped at the 10 m value). Only cells within 50 km of a point count.
* People: GHS-POP epochs, interpolated, times the cell's flooded share (same rule as lecz_population.py).
* Vertical datum: GTSM levels are above mean sea level; the DEM is on the EGM2008 geoid. They differ by the mean
  dynamic topography, up to about +/-1 m in places and mostly within +/-0.5 m. No correction is applied; the columns
  ``_m05`` and ``_p05`` repeat the calculation with the water level 0.5 m lower and 0.5 m higher.
* No flood defences are used, so exposure is overstated where there are dykes.
* ``_5m`` columns cap the water level at 5 m (the 5 m zone sensitivity).
Outputs: surge_pop_below_water_country_year.parquet, surge_pop_below_water_adm2_year_<ISO>.parquet
"""

import logging
import sys
import tempfile
import zipfile

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from scipy.spatial import cKDTree

from climate_risk.data.gadm import load_units_in_country

sys.path.insert(0, str(Path(__file__).parent))
from lecz import (
    LEVEL_THRESHOLDS,
    nm,
)
from lecz_population import EPOCHS, ISOS, epoch_population
from surge_covariates import DISTANCE_CAP_KM, EARTH_KM, OUT, YEARS, annual_maxima, unit_xyz

TIDE = Path("data/raw/covariates/gtsm_total_water_level")
LEVELS = np.array(LEVEL_THRESHOLDS)
log = logging.getLogger("pop_below_water")


def annual_max_water_level() -> np.ndarray:
    """Annual maximum total water level per point: array (years, stations); cached."""
    cache = OUT / "gtsm_total_water_level_annual_max.npz"
    if cache.exists():
        return np.load(cache)["maxima"]
    _, lon, lat = annual_maxima()
    rows = []
    for year in YEARS:
        best = None
        with (
            tempfile.TemporaryDirectory() as folder,
            zipfile.ZipFile(TIDE / f"total_water_level_dailymax_{year}.zip") as zf,
        ):
            for name in sorted(zf.namelist()):
                with xr.open_dataset(zf.extract(name, folder)) as ds:
                    assert np.array_equal(ds.station_x_coordinate.values, lon) and np.array_equal(
                        ds.station_y_coordinate.values, lat
                    )
                    m = ds["waterlevel"].max("time", skipna=True).values
                best = m if best is None else np.fmax(best, m)
        rows.append(best)
        log.info("water level %d", year)
    maxima = np.vstack(rows).astype(np.float32)
    np.savez_compressed(cache, maxima=maxima)
    return maxima


def flooded_share(cells_levels: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Share of each cell's land reached at water ``level`` (per cell): linear between the stored levels."""
    x = np.clip(level, 0.0, LEVELS[-1])
    hi = np.clip(np.searchsorted(LEVELS, x, side="left"), 0, len(LEVELS) - 1)
    lo = np.maximum(hi - 1, 0)
    f_hi = np.take_along_axis(cells_levels, hi[:, None], axis=1)[:, 0]
    f_lo = np.where(hi > 0, np.take_along_axis(cells_levels, lo[:, None], axis=1)[:, 0], 0.0)
    x_lo = np.where(hi > 0, LEVELS[lo], 0.0)
    span = LEVELS[hi] - x_lo
    t = np.clip((x - x_lo) / np.where(span > 0, span, 1), 0, 1)
    return f_lo + t * (f_hi - f_lo)


CHUNK = 1_500_000
VARIANTS = (("", 0.0, None), ("_m05", -0.5, None), ("_p05", 0.5, None), ("_5m", 0.0, 5.0))


def epoch_population_cached(cells: pd.DataFrame) -> np.ndarray:
    """GHS-POP at every cell and epoch, float32, kept on disk as a memory map (read once, ~1 GB)."""
    cache = OUT / "lecz_cells_levels_pop_epochs.npy"
    if not cache.exists():
        np.save(cache, epoch_population(cells.assign(frac10=1.0)))
    return np.load(cache, mmap_mode="r")


def accumulate(
    codes: np.ndarray,
    n_units: int,
    station: np.ndarray,
    pop: np.ndarray,
    frac_levels: np.ndarray,
    rows: np.ndarray,
    water: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Sums per unit and year over the cells in ``rows`` (indices), in blocks of CHUNK cells to bound memory.

    Returns arrays (years, units): people below water for each variant, people, and people where the level exceeds
    the top stored level (10 m).
    """
    out = {f"pop_below_water{tag}": np.zeros((len(YEARS), n_units)) for tag, _, _ in VARIANTS}
    out["people"] = np.zeros((len(YEARS), n_units))
    out["over10"] = np.zeros((len(YEARS), n_units))
    for start in range(0, len(rows), CHUNK):
        block = rows[start : start + CHUNK]
        c, sk = codes[start : start + CHUNK], station[block]
        pk, fk = np.asarray(pop[block]), frac_levels[block]
        for yi, year in enumerate(YEARS):
            epoch_hi = min(int(np.searchsorted(EPOCHS, year, side="left")), len(EPOCHS) - 1)
            epoch_lo = max(epoch_hi - 1, 0)
            t = 0.0 if epoch_hi == epoch_lo else (year - EPOCHS[epoch_lo]) / (EPOCHS[epoch_hi] - EPOCHS[epoch_lo])
            people = (pk[:, epoch_lo] * (1 - t) + pk[:, epoch_hi] * t).astype(np.float64)
            wl = water[yi, sk].astype(np.float64)
            for tag, shift, cap in VARIANTS:
                level = wl + shift if cap is None else np.minimum(wl + shift, cap)
                out[f"pop_below_water{tag}"][yi] += np.bincount(
                    c, weights=people * flooded_share(fk, level), minlength=n_units
                )
            out["people"][yi] += np.bincount(c, weights=people, minlength=n_units)
            out["over10"][yi] += np.bincount(c, weights=people * (wl > LEVELS[-1]), minlength=n_units)
        log.info("block %d of %d", start // CHUNK + 1, -(-len(rows) // CHUNK))
    return out


def to_table(sums: dict[str, np.ndarray], names: list[str], key: str, all_units: list[str]) -> pd.DataFrame:
    frames = []
    for yi, year in enumerate(YEARS):
        record = {key: names, "year": year}
        for tag, _, _ in VARIANTS:
            record[f"pop_below_water{tag}"] = sums[f"pop_below_water{tag}"][yi]
        record["water_over_10m_share"] = sums["over10"][yi] / np.maximum(sums["people"][yi], 1e-9)
        frames.append(pd.DataFrame(record))
    t = pd.concat(frames, ignore_index=True)
    full = pd.MultiIndex.from_product([all_units, YEARS], names=[key, "year"]).to_frame(index=False)
    t = full.merge(t, how="left", on=[key, "year"])
    value_columns = [c for c in t.columns if c.startswith(("pop_below", "water_over"))]
    t[value_columns] = t[value_columns].fillna(0.0)
    for c in [c for c in value_columns if c.startswith("pop_below")]:
        t["ln_" + c] = np.log1p(t[c])
    return t


def main() -> None:
    water = annual_max_water_level()
    _, slon, slat = annual_maxima()
    cells = pd.read_parquet(OUT / "lecz_cells_levels.parquet")
    cells["iso3"] = cells.iso3.replace({"ROM": "ROU", "TMP": "TLS", "ZAR": "COD"})
    frac_levels = np.column_stack(
        [cells[f"frac{nm(t)}"].fillna(0).to_numpy(dtype=np.float32) for t in LEVEL_THRESHOLDS]
    )
    iso3 = cells.iso3.copy()
    lon = -180 + (cells.col.to_numpy() + 0.5) / 120
    lat = 90 - (cells.row.to_numpy() + 0.5) / 120
    pop = epoch_population_cached(cells)
    del cells
    dist, idx = cKDTree(unit_xyz(slon, slat)).query(
        unit_xyz(lon, lat), distance_upper_bound=DISTANCE_CAP_KM / EARTH_KM, workers=-1
    )
    station = np.where(np.isfinite(dist), idx, -1).astype(np.int64)
    del dist, idx
    panel_iso = (
        pd.read_parquet("data/processed/covariates/global_country_year.parquet", columns=["ISO"]).ISO.unique().tolist()
    )
    keep = np.flatnonzero(iso3.notna().to_numpy() & (station >= 0))
    codes, names = pd.factorize(iso3.iloc[keep])
    sums = accumulate(codes, len(names), station, pop, frac_levels, keep, water)
    country = to_table(sums, list(names), "ISO", sorted(set(panel_iso) | set(iso3.dropna())))
    country.to_parquet(OUT / "surge_pop_below_water_country_year.parquet")
    log.info("country table %s", country.shape)
    points = gpd.GeoDataFrame({"i": np.arange(len(iso3))}, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    for iso in ISOS:
        units = load_units_in_country(iso, 2, Path("data"))
        gid = "gid" if "gid" in units.columns else [c for c in units.columns if c.upper().startswith("GID")][0]
        units = units[[gid, "geometry"]].to_crs("EPSG:4326")
        near = points[(iso3 == iso).to_numpy() & (station >= 0)]
        joined = gpd.sjoin(near, units, how="inner", predicate="within")
        joined = joined[~joined.i.duplicated()]
        rows = joined.i.to_numpy()
        if len(rows):
            acodes, anames = pd.factorize(joined[gid].to_numpy())
            asums = accumulate(acodes, len(anames), station, pop, frac_levels, rows, water)
        else:  # landlocked: no cells
            anames, asums = (
                [],
                {
                    k: np.zeros((len(YEARS), 0))
                    for k in [f"pop_below_water{t}" for t, _, _ in VARIANTS] + ["people", "over10"]
                },
            )
        table = to_table(asums, list(anames), "gid", units[gid].tolist())
        table.insert(1, "ISO", iso)
        table.to_parquet(OUT / f"surge_pop_below_water_adm2_year_{iso}.parquet")
        log.info("%s done", iso)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
