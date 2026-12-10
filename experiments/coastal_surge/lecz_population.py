"""
People living in the Low Elevation Coastal Zone (LECZ) per country-year and per ADM2 atom, 1981-2025.

LECZ cells come from ``lecz.py v2`` (fraction of land in the sea-connected zone at or below 10 m and 5 m, per 30
arc-second cell). GHS-POP R2023A has five-yearly epochs; the zone fraction is held fixed, so population in the zone
is the epoch population times the fraction, and years between epochs are linearly interpolated (the same rule as
the other population layers). Epochs 1980-2030 are read; 2026-2030 are not used.

Outputs (data/processed/coastal_surge/, not in git):
  lecz_pop_country_year.parquet   ISO, year, pop_lecz10, pop_lecz5
  lecz_pop_adm2_year_<ISO>.parquet  gid, ISO, year, pop_lecz10, pop_lecz5  (LAO NPL CRI ZMB MAR BFA)
Usage: pixi run python experiments/coastal_surge/lecz_population.py
"""

import logging

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from climate_risk.data.gadm import load_units_in_country

OUT = Path("data/processed/coastal_surge")
EPOCHS = list(range(1980, 2031, 5))
YEARS = list(range(1981, 2026))
ISOS = ("LAO", "NPL", "CRI", "ZMB", "MAR", "BFA")
log = logging.getLogger("lecz_population")
logging.basicConfig(level=logging.INFO)


def epoch_population(cells: pd.DataFrame) -> np.ndarray:
    """GHS-POP at every cell, one column per epoch. GHSL (row, col) is ours (row - 108, col + 1); see lecz_check.py."""
    out = np.zeros((len(cells), len(EPOCHS)), dtype=np.float32)
    rows, cols = cells.row.to_numpy() - 108, cells.col.to_numpy() + 1
    for j, epoch in enumerate(EPOCHS):
        path = f"/vsizip/data/ghsl/GHS_POP_E{epoch}_GLOBE_R2023A_4326_30ss_V1_0.zip/GHS_POP_E{epoch}_GLOBE_R2023A_4326_30ss_V1_0.tif"
        with rasterio.open(path) as src:
            assert src.shape == (21384, 43202)
            raster = src.read(1, out_dtype="float32")
        ok = (rows >= 0) & (rows < raster.shape[0]) & (cols < raster.shape[1])
        values = np.where(ok, raster[np.clip(rows, 0, raster.shape[0] - 1), np.clip(cols, 0, raster.shape[1] - 1)], 0)
        out[:, j] = np.maximum(values, 0)
        log.info(
            "epoch %d read, %.0f people in the 10 m zone", epoch, float((out[:, j] * cells.frac10.to_numpy()).sum())
        )
    return out


def by_group(cells: pd.DataFrame, pop: np.ndarray, key: pd.Series) -> pd.DataFrame:
    """Group sums at the epochs, interpolated linearly to every year. Returns long table of key, year, pop10, pop5."""
    ok = key.notna().to_numpy()
    if not ok.any():  # landlocked: no cells in the zone
        return pd.DataFrame({"key": [], "year": [], "pop_lecz10": [], "pop_lecz5": []})
    frames = []
    for column, tag in (("frac10", "pop_lecz10"), ("frac5", "pop_lecz5")):
        weighted = pd.DataFrame(pop[ok] * cells[column].to_numpy()[ok, None], columns=EPOCHS)
        sums = weighted.groupby(key[ok].to_numpy()).sum()
        yearly = np.vstack([np.interp(YEARS, EPOCHS, row) for row in sums.to_numpy()])
        frames.append(pd.DataFrame(yearly, index=sums.index, columns=YEARS).stack().rename(tag))
    out = pd.concat(frames, axis=1).reset_index()
    out.columns = ["key", "year", "pop_lecz10", "pop_lecz5"]
    return out


def main() -> None:
    cells = pd.read_parquet(OUT / "lecz_cells_v2.parquet", columns=["row", "col", "frac10", "frac5", "iso3"])
    # World Bank codes that differ from the panel's (GADM / ISO) codes
    cells["iso3"] = cells.iso3.replace({"ROM": "ROU", "TMP": "TLS", "ZAR": "COD"})
    cells["frac10"] = cells.frac10.fillna(0)
    cells["frac5"] = cells.frac5.fillna(0)
    log.info("%d cells", len(cells))
    pop = epoch_population(cells)
    country = by_group(cells, pop, cells.iso3).rename(columns={"key": "ISO"})
    country.to_parquet(OUT / "lecz_pop_country_year.parquet")
    log.info("country-year table: %s", country.shape)
    lon = -180 + (cells.col.to_numpy() + 0.5) / 120
    lat = 90 - (cells.row.to_numpy() + 0.5) / 120
    points = gpd.GeoDataFrame({"i": np.arange(len(cells))}, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    for iso in ISOS:
        units = load_units_in_country(iso, 2, Path("data"))
        gid = "gid" if "gid" in units.columns else [c for c in units.columns if c.upper().startswith("GID")][0]
        units = units[[gid, "geometry"]].to_crs("EPSG:4326")
        joined = gpd.sjoin(points, units, how="inner", predicate="within")
        joined = joined[~joined.i.duplicated()]
        key = pd.Series(np.nan, index=np.arange(len(cells)), dtype=object)
        key.loc[joined.i.to_numpy()] = joined[gid].to_numpy()
        table = by_group(cells, pop, key).rename(columns={"key": "gid"})
        full = pd.MultiIndex.from_product([units[gid].tolist(), YEARS], names=["gid", "year"]).to_frame(index=False)
        table = full.merge(table, how="left", on=["gid", "year"]).fillna({"pop_lecz10": 0.0, "pop_lecz5": 0.0})
        table.insert(1, "ISO", iso)
        table.to_parquet(OUT / f"lecz_pop_adm2_year_{iso}.parquet")
        log.info(
            "%s: %d atoms, %.0f people in the 10 m zone in 2015",
            iso,
            units.shape[0],
            table[table.year == 2015].pop_lecz10.sum(),
        )


if __name__ == "__main__":
    main()
