"""
Task 9 Dec, section 3, step 1: monthly country series of rain, air temperature, evaporative demand and soil moisture, all countries.

Same definitions as ``drought_damage/monthly.py`` (ERA5 monthly precipitation and 2 m temperature 1979-2023, ERA5-Land layer-1
soil moisture 1981-2023, Thornthwaite 1948 evapotranspiration per pixel from the pixel's own monthly temperature climatology and
day length, soil anomaly = month minus its calendar-month mean over all years, divided by that month's sd, per pixel), but for every
country polygon of ``boundaries_country.gpkg`` and with one month at a time in memory:
    pass 1  per pixel: calendar-month means of temperature (heat index) and sums of soil moisture (mean and sd)
    pass 2  per month: the fields, then the area-weighted country means over valid pixels (no cropland layer: area weights)
The country means are of pixel values (PET and the soil anomaly are made before averaging).

Needs: drought/download.py (precip, soil), drought_damage/download.py (t2m).
Climatologies (heat index, soil mean and sd) use the reference years only (REF_END, 1979/1981-2023), so adding later years does not
change any earlier value. ``--extend`` computes only the months after REF_END and appends them to the existing output.

Usage: ``pixi run python -I experiments/drought_output/monthly_global.py [--extend]``
Output: data/processed/drought_output/country_monthly.parquet (ISO, year, month, p_mm, t_c, pet_mm, soil_anom)
"""

import logging
import sys

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import xarray as xr

from climate_risk.data.covariate_table import PolygonReducer

RAW = Path("data/raw/covariates/drought")
GLOBAL = Path("data/processed/covariates/global")
OUT = Path("data/processed/drought_output/country_monthly.parquet")
REF_END = 2023
LAST = 2024
MID_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
_log = logging.getLogger("monthly_global")


class Series:
    """The months of one variable across its blocks, read one month at a time."""

    def __init__(self, kind: str, variable: str, first: int, last: int = LAST) -> None:
        self.parts = []
        self.index: list[tuple[int, int]] = []
        for path in sorted(RAW.glob(f"{kind}_*.nc")):
            data = xr.open_dataset(path, chunks=None)
            time = "valid_time" if "valid_time" in data.dims else "time"
            array = data[variable].rename({time: "time"}).reset_coords(drop=True).transpose("time", ...)
            months = array["time"].to_numpy().astype("datetime64[M]")
            self.parts.append(array)
            self.index += [(len(self.parts) - 1, i) for i in range(len(months))]
            self.months = months if len(self.parts) == 1 else np.concatenate([self.months, months])
        expected = np.arange(np.datetime64(f"{first}-01"), np.datetime64(f"{last + 1}-01"))
        if not np.array_equal(self.months, expected):
            raise ValueError(f"{kind}: expected every month from {first} to {last}, found {len(self.months)}")
        self.latitude = self.parts[0]["latitude"].to_numpy()
        self.longitude = self.parts[0]["longitude"].to_numpy()

    def __len__(self) -> int:
        return len(self.index)

    def get(self, i: int) -> np.ndarray:
        part, k = self.index[i]
        return self.parts[part].isel(time=k).to_numpy().astype("float64")


def wrapped(longitude: np.ndarray) -> np.ndarray:
    return ((longitude + 180) % 360) - 180


def daylight_hours(latitude: np.ndarray) -> np.ndarray:
    phi = np.radians(latitude)[None, :]
    delta = 0.409 * np.sin(2 * np.pi * MID_DOY / 365 - 1.39)[:, None]
    return 24 / np.pi * np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    countries = gpd.read_file(GLOBAL / "boundaries_country.gpkg").reset_index(drop=True)
    iso = countries["GID_0"].to_numpy()
    rain, temp = Series("precip", "tp", 1979), Series("t2m", "t2m", 1979)
    assert np.array_equal(rain.latitude, temp.latitude) and np.array_equal(rain.longitude, temp.longitude)
    soil = Series("soil", "swvl1", 1981)
    _log.info("building reducers")
    r25 = PolygonReducer(countries.geometry, wrapped(rain.longitude), rain.latitude)
    r10 = PolygonReducer(countries.geometry, wrapped(soil.longitude), soil.latitude)

    # Pass 1: heat index from the climatology of temperature; soil moisture mean and sd per calendar month.
    n_temp = (REF_END - 1979 + 1) * 12
    n_soil = (REF_END - 1981 + 1) * 12
    clim = np.zeros((12, *temp.get(0).shape))
    for i in range(n_temp):
        clim[i % 12] += temp.get(i) - 273.15
    clim /= n_temp // 12
    heat = ((np.maximum(clim, 0) / 5) ** 1.514).sum(axis=0)
    a = 6.75e-7 * heat**3 - 7.71e-5 * heat**2 + 1.792e-2 * heat + 0.49239
    hours = daylight_hours(temp.latitude)
    heat_safe = np.where(heat > 0, heat, np.nan)
    shape10 = soil.get(0).shape
    s1, s2, n = np.zeros((12, *shape10)), np.zeros((12, *shape10)), np.zeros(12)
    for i in range(n_soil):
        x = soil.get(i)
        s1[i % 12] += x
        s2[i % 12] += x**2
        n[i % 12] += 1
    soil_mean = s1 / n[:, None, None]
    soil_sd = np.sqrt(np.maximum(s2 / n[:, None, None] - soil_mean**2, 0) * n[:, None, None] / (n[:, None, None] - 1))
    del s1, s2
    _log.info("pass 1 done")

    # Pass 2: country means per month.
    extend = "--extend" in sys.argv
    rows = []
    soil_start = len(rain) - len(soil)
    for i in range(n_temp if extend else 0, len(rain)):
        m = i % 12
        t = temp.get(i) - 273.15
        with np.errstate(invalid="ignore", divide="ignore"):
            base = 16 * (10 * np.maximum(t, 0) / heat_safe) ** a
        pet = np.where(t >= 26.5, -415.85 + 32.24 * t - 0.43 * t**2, np.where(t > 0, base, 0.0))
        pet = np.nan_to_num(pet, nan=0.0) * (hours[m][:, None] / 12) * (DAYS[m] / 30)
        p_mm = np.maximum(rain.get(i), 0.0) * DAYS[m] * 1000.0
        row = {"p_mm": r25.mean(p_mm), "t_c": r25.mean(t), "pet_mm": r25.mean(pet)}
        j = i - soil_start
        if j >= 0:
            with np.errstate(invalid="ignore", divide="ignore"):
                z = np.where(soil_sd[m] > 0, (soil.get(j) - soil_mean[m]) / soil_sd[m], np.nan)
            row["soil_anom"] = r10.mean(z)
        else:
            row["soil_anom"] = np.full(len(iso), np.nan)
        year = 1979 + i // 12
        rows.append(pl.DataFrame({"ISO": iso, "year": year, "month": m + 1, **row}, nan_to_null=True))
        if m == 11:
            _log.info("year %d done", year)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table = pl.concat(rows)
    if extend:
        table = pl.concat([pl.read_parquet(OUT).filter(pl.col("year") <= REF_END), table])
    table.write_parquet(OUT)
    print(
        table.group_by("ISO")
        .agg(pl.col("p_mm").null_count().alias("p_null"), pl.col("soil_anom").null_count().alias("soil_null"))
        .filter((pl.col("p_null") > 0) | (pl.col("soil_null") > 30))
        .sort("ISO")
    )
    print(table.shape, table["ISO"].n_unique())


if __name__ == "__main__":
    main()
