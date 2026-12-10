"""
Task 8 Dec, part (b), step 2: monthly country series of rain, air temperature, evaporative demand and soil moisture.

Per country (area-weighted over the country polygon, pixels cut to its bounding box first):
    p_mm      ERA5 total precipitation, mm per month (monthly mean m/day times days in month)
    t_c       ERA5 2 m air temperature, degrees C
    pet_mm    potential evapotranspiration by the Thornthwaite (1948) method, computed per pixel from monthly temperature and
              day length (mid-month, latitude), mm per month; the heat index comes from each pixel's own 1981-2023 monthly mean
    soil_anom ERA5-Land layer-1 soil moisture, each month minus its calendar-month mean over 1981-2023 / that month's sd, per pixel
Months 1979-01 to 2023-12 (soil from 1981). No cropland layer is in the repo, so countries are weighted by area.

Needs: drought/download.py (precip, soil), drought_damage/download.py (t2m).
Usage: ``pixi run python experiments/drought_damage/monthly.py``
Output: data/processed/covariates/drought/crop_monthly.parquet
"""

import logging

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import xarray as xr

from climate_risk.data import drought_stats as ds
from climate_risk.data.covariate_table import PolygonReducer

RAW = Path("data/raw/covariates/drought")
GLOBAL = Path("data/processed/covariates/global")
OUT = Path("data/processed/covariates/drought/crop_monthly.parquet")
ISOS = ["LAO", "NPL", "ZMB", "BFA", "CRI", "MAR", "IND"]
FIRST, LAST = 1979, 2023
MID_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
_log = logging.getLogger("crop_monthly")


def load(kind: str, variable: str, box: tuple[float, float, float, float]) -> xr.DataArray:
    """All blocks of one variable cut to (west, south, east, north), longitudes in -180..180, shape (time, lat, lon)."""
    west, south, east, north = box
    parts = []
    for path in sorted(RAW.glob(f"{kind}_*.nc")):
        data = xr.open_dataset(path, chunks=None)
        time = "valid_time" if "valid_time" in data.dims else "time"
        array = data[variable].rename({time: "time"}).reset_coords(drop=True)
        array = array.assign_coords(longitude=((array["longitude"] + 180) % 360) - 180).sortby("longitude")
        parts.append(array.sel(latitude=slice(north, south), longitude=slice(west, east)).load())
    out = xr.concat(parts, dim="time")
    months = out["time"].to_numpy().astype("datetime64[M]")
    assert np.array_equal(np.diff(months).astype(int), np.ones(len(months) - 1)), f"{kind}: months not consecutive"
    return out


def daylight_hours(latitude: np.ndarray) -> np.ndarray:
    """Hours of daylight at mid-month, shape (12, lat)."""
    phi = np.radians(latitude)[None, :]
    delta = 0.409 * np.sin(2 * np.pi * MID_DOY / 365 - 1.39)[:, None]
    cos_h = np.clip(-np.tan(phi) * np.tan(delta), -1, 1)
    return 24 / np.pi * np.arccos(cos_h)


def thornthwaite(t: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """PET (mm/month) for t of shape (months from a January, lat, lon), heat index from the series' own calendar-month means."""
    months = t.shape[0]
    clim = np.stack([t[m::12].mean(axis=0) for m in range(12)])
    heat = (np.maximum(clim, 0) / 5) ** 1.514
    index = heat.sum(axis=0)
    a = 6.75e-7 * index**3 - 7.71e-5 * index**2 + 1.792e-2 * index + 0.49239
    out = np.zeros_like(t, dtype=np.float64)
    hours = daylight_hours(latitude)
    for m in range(12):
        tm = t[m::12].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            base = 16 * (10 * np.maximum(tm, 0) / np.where(index > 0, index, np.nan)) ** a
        hot = -415.85 + 32.24 * tm - 0.43 * tm**2
        pet = np.where(tm >= 26.5, hot, np.where(tm > 0, base, 0.0))
        pet = np.nan_to_num(pet, nan=0.0)
        out[m::12] = pet * (hours[m][None, :, None] / 12) * (DAYS[m] / 30)
    assert out.shape[0] == months
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    countries = gpd.read_file(GLOBAL / "boundaries_country.gpkg").reset_index(drop=True)
    frames = []
    for iso in ISOS:
        shape = countries[countries["GID_0"] == iso].geometry
        west, south, east, north = (float(v) for v in shape.total_bounds)
        box = (west - 0.3, south - 0.3, east + 0.3, north + 0.3)
        rain = load("precip", "tp", box)
        temp = load("t2m", "t2m", box)
        assert rain.sizes == temp.sizes and np.array_equal(rain["latitude"], temp["latitude"]), iso
        lat = rain["latitude"].to_numpy()
        days = np.tile(DAYS, rain.sizes["time"] // 12)
        p_mm = np.maximum(rain.to_numpy(), 0.0) * days[:, None, None] * 1000.0
        t_c = temp.to_numpy() - 273.15
        pet = thornthwaite(t_c, lat)
        reducer = PolygonReducer(shape.reset_index(drop=True), rain["longitude"].to_numpy(), lat)
        soil = load("soil", "swvl1", box)
        soil_anom = ds.monthly_anomaly(soil.to_numpy())
        sreducer = PolygonReducer(
            shape.reset_index(drop=True), soil["longitude"].to_numpy(), soil["latitude"].to_numpy()
        )
        times = rain["time"].to_numpy().astype("datetime64[M]")
        soil_times = soil["time"].to_numpy().astype("datetime64[M]")
        soil_series = {t: sreducer.mean(soil_anom[i])[0] for i, t in enumerate(soil_times)}
        rows = []
        for i, t in enumerate(times):
            rows.append(
                {
                    "ISO": iso,
                    "year": int(str(t)[:4]),
                    "month": int(str(t)[5:7]),
                    "p_mm": float(reducer.mean(p_mm[i])[0]),
                    "t_c": float(reducer.mean(t_c[i])[0]),
                    "pet_mm": float(reducer.mean(pet[i])[0]),
                    "soil_anom": float(soil_series.get(t, np.nan)),
                }
            )
        frames.append(pl.DataFrame(rows))
        _log.info("%s done: %d months, pixels %s", iso, len(rows), p_mm.shape[1:])
    table = pl.concat(frames)
    assert table.filter(pl.col("year") >= 1981)["p_mm"].null_count() == 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(OUT)
    print(
        table.group_by("ISO").agg(
            pl.col("p_mm").sum().alias("p_total"),
            pl.col("pet_mm").mean().alias("pet_mean"),
            pl.col("t_c").mean().alias("t_mean"),
        )
    )


if __name__ == "__main__":
    main()
