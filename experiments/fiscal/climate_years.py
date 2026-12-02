"""
The climate of any target year (task 1 Dec b, step 4): a 20-year window per CMIP6 model, as in the two fixed windows.

For target year Y the window is Y-9 to Y+10 (so 2050 is 2041-2060 and 2090 is 2081-2100); after 2090 it stays
2081-2100 and the case is flagged. Per model, against its own 1995-2014:

    global warming            for the storm-frequency scaling (CLIMADA's Knutson table, applied per degree, so any
                              warming can be used; the median model's window mean is taken)
    wettest 5 days            relative change in each country's population-weighted mean, turned into ERA5 sd units
    drought rain indices      change in the mean yearly lowest SPI-3 and SPI-12

Yearly series are built once and cached under ``data/processed/fiscal/``. Needs ``download_years.py``.
Usage: ``pixi run python experiments/fiscal/climate_years.py [rain|warming|drought]``
"""

import logging
import sys
import tempfile
import zipfile

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cmip6"))

from country_deltas import ERA5_BASELINE, GLOBAL, to_lattice

from climate_risk.data import cmip6, cmip6_pr, cmip6_tas
from climate_risk.data import drought_stats as ds
from climate_risk.data.covariate_table import PolygonReducer

CACHE = Path("data")
OUT = CACHE / "processed" / "fiscal"
RAIN_YEARLY = OUT / "rx5day_yearly.parquet"
WARMING_YEARLY = OUT / "warming_yearly.parquet"
SPI_YEARLY = OUT / "spi_yearly.parquet"
COUNTRY_TABLE = CACHE / "processed" / "covariates" / "global_country_year.parquet"
EMULATOR = Path("results/2026-11-27b-emulator")
BASE = (1995, 2014)
FIRST_TARGET, LAST_CENTRE, END = 2024, 2090, 2100
NOW = 2023  # the year of the observed weather; the delta method measures every change from the window centred on it
SCENARIOS = {1: "ssp1_2_6", 2: "ssp2_4_5", 3: "ssp3_7_0", 5: "ssp5_8_5"}
# The rainfall index files spell the scenarios without underscores.
SHORT = {"ssp126": "ssp1_2_6", "ssp245": "ssp2_4_5", "ssp370": "ssp3_7_0", "ssp585": "ssp5_8_5"}
BAND, BLOCK = 30, 10  # latitude rows and years handled at a time
# The index is computed block by block, with the two fixed windows as blocks of their own: its running sums carry
# rounding that depends on where they start, which matters in very dry cells (SPI-3), and this reproduces those windows.
SPI_BLOCKS = [(2015, 2040), (2041, 2060), (2061, 2080), (2081, 2100)]
_log = logging.getLogger("climate_years")


def lattice() -> tuple[np.ndarray, PolygonReducer, np.ndarray, np.ndarray, np.ndarray]:
    boundaries = gpd.read_file(GLOBAL / "boundaries_country.gpkg").reset_index(drop=True)
    with xr.open_dataset(GLOBAL / "era5_daily_2020.nc") as template:
        lon, lat = template["longitude"].to_numpy(), template["latitude"].to_numpy()
    reducer = PolygonReducer(boundaries.geometry, lon, lat)
    people = np.load(GLOBAL / "population_era5_daily_2020.npy")
    return boundaries["GID_0"].to_numpy(), reducer, people, lon, lat


def yearly_table(isos: np.ndarray, years: np.ndarray, columns: dict[str, np.ndarray], **labels: str) -> pl.DataFrame:
    """Long table from arrays of years x countries."""
    return pl.DataFrame(
        {
            "ISO": np.tile(isos, len(years)),
            "year": np.repeat(years.astype(np.int32), len(isos)),
            **{name: values.ravel() for name, values in columns.items()},
        },
        nan_to_null=True,
    ).with_columns(**{name: pl.lit(value) for name, value in labels.items()})


def build_rain() -> None:
    """Population-weighted country rx5day of every CMIP6 model and year on disk (1995 onward)."""
    isos, reducer, people, lon, lat = lattice()
    parts = []
    for archive in sorted(cmip6.raw_directory(CACHE).glob("*.bin")):
        with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as scratch:
            for member in bundle.namelist():
                if not member.endswith(".nc"):
                    continue
                model, experiment = cmip6.split_name(Path(member).name)
                bundle.extract(member, scratch)
                field = cmip6.read_rx5day(Path(scratch) / member)
                (Path(scratch) / member).unlink()
                years = np.array([y for y in field["year"].to_numpy() if BASE[0] <= y <= END])
                if not len(years):
                    continue
                values = reducer.weighted_mean(to_lattice(field.sel(year=years), lon, lat), people)
                name = model.lower().replace("-", "_")
                long = SHORT.get(experiment, experiment)
                parts.append(yearly_table(isos, years, {"rx5day": values}, model=name, experiment=long))
                _log.info("rain %s %s %d-%d", model, experiment, years.min(), years.max())
    pl.concat(parts).write_parquet(RAIN_YEARLY)


def archives(module, kind: str, model: str, experiment: str) -> list[Path]:
    """The first download of a (model, scenario) and the file with its missing years."""
    name = f"{model}_{experiment}.zip"
    return [module.raw_directory(CACHE) / name, CACHE / "raw" / "covariates" / f"cmip6_{kind}_gaps" / name]


def build_warming() -> None:
    rows = []
    for history in sorted(cmip6_tas.raw_directory(CACHE).glob("*_historical.zip")):
        model = history.stem.removesuffix("_historical")
        _, past = cmip6_tas.read_global_mean(history)
        base = float(past.sel(year=slice(*BASE)).mean())
        for experiment in SCENARIOS.values():
            files = archives(cmip6_tas, "tas", model, experiment)
            if not files[0].exists():
                continue
            if not files[1].exists():
                _log.warning("warming %s %s: missing years not downloaded", model, experiment)
                continue
            series = xr.concat([cmip6_tas.read_global_mean(f)[1] for f in files], dim="year").sortby("year")
            years = series["year"].to_numpy()
            if not set(range(2015, END + 1)) <= set(years.tolist()) or len(np.unique(years)) != len(years):
                _log.warning("warming %s %s: years incomplete or repeated", model, experiment)
                continue
            rows += [
                {"model": model, "experiment": experiment, "year": int(y), "anomaly": float(v) - base}
                for y, v in zip(years, series.to_numpy(), strict=True)
            ]
            _log.info("warming %s %s", model, experiment)
    pl.DataFrame(rows).write_parquet(WARMING_YEARLY)


def build_drought() -> None:
    """Yearly lowest SPI-3 and SPI-12 per model and country, gamma fitted to the model's 1995-2014."""
    isos, reducer, people, lon, lat = lattice()
    parts = []
    for history in sorted(cmip6_pr.raw_directory(CACHE).glob("*_historical.zip")):
        model = history.stem.removesuffix("_historical")
        past = cmip6_pr.read_monthly(history)
        reference = past.sel(time=slice((BASE[0] - 1) * 12, BASE[1] * 12 + 11)).to_numpy().astype(np.float64)
        for experiment in ("historical", *SCENARIOS.values()):
            if experiment == "historical":
                field, blocks = past, [BASE]
            else:
                files = archives(cmip6_pr, "pr", model, experiment)
                if not all(f.exists() for f in files):
                    continue
                pieces = [past.sel(time=slice(None, BASE[1] * 12 + 11)), *(cmip6_pr.read_monthly(f) for f in files)]
                if any(not np.array_equal(p["latitude"], past["latitude"]) for p in pieces):
                    _log.warning("drought %s %s: grids differ", model, experiment)
                    continue
                field, blocks = xr.concat(pieces, dim="time").sortby("time"), SPI_BLOCKS
            for first, last in blocks:
                # One year before the first, so that its 12-month totals exist.
                part = field.sel(time=slice((first - 1) * 12, last * 12 + 11))
                if not np.array_equal(part["time"].to_numpy(), np.arange((first - 1) * 12, last * 12 + 12)):
                    _log.warning("drought %s %s: months of %d-%d incomplete", model, experiment, first, last)
                    continue
                years = np.arange(first, last + 1)
                columns = {}
                for window in (3, 12):
                    # The index is cell by cell, so latitude bands keep the memory small on the finest grids.
                    bands = [
                        ds.yearly_minimum(
                            ds.spi(
                                part.isel(latitude=slice(s, s + BAND)).to_numpy().astype(np.float64),
                                window,
                                reference=reference[:, s : s + BAND],
                            )
                        )[1:].astype(np.float32)
                        for s in range(0, part.sizes["latitude"], BAND)
                    ]
                    values = xr.DataArray(
                        np.concatenate(bands, axis=1),
                        dims=("year", "latitude", "longitude"),
                        coords={"year": years, "latitude": past["latitude"], "longitude": past["longitude"]},
                    )
                    country = [
                        reducer.weighted_mean(to_lattice(values.isel(year=slice(s, s + BLOCK)), lon, lat), people)
                        for s in range(0, len(years), BLOCK)
                    ]
                    columns[f"spi{window}_min"] = np.concatenate(country, axis=0)
                parts.append(yearly_table(isos, years, columns, model=model, experiment=experiment))
                _log.info("drought %s %s", model, experiment)
    pl.concat(parts).write_parquet(SPI_YEARLY)


def window_of(year: int) -> tuple[int, int, bool]:
    """First and last year of the target year's window, and whether it had to be held back at 2081-2100."""
    if not FIRST_TARGET <= year <= END:
        raise ValueError(f"the year must lie in {FIRST_TARGET}-{END}, got {year}")
    centre = min(year, LAST_CENTRE)
    return centre - 9, centre + 10, year > LAST_CENTRE


def changes(table: pl.DataFrame, experiment: str, first: int, last: int, columns: list[str]) -> pl.DataFrame:
    """Per country and model: window mean and historical mean of each column (windows with 15 years or more)."""

    def means(part: pl.DataFrame, suffix: str) -> pl.DataFrame:
        grouped = part.group_by("ISO", "model").agg(
            pl.len().alias("years"), *[pl.col(c).mean().alias(f"{c}{suffix}") for c in columns]
        )
        return grouped.filter(pl.col("years") >= 15).drop("years")

    then = means(table.filter(pl.col("experiment") == "historical", pl.col("year").is_between(*BASE)), "_then")
    ahead = means(table.filter(pl.col("experiment") == experiment, pl.col("year").is_between(first, last)), "")
    return ahead.join(then, on=["ISO", "model"])


def window_means(table: pl.DataFrame, experiment: str, first: int, last: int, columns: list[str]) -> pl.DataFrame:
    """
    Per country and model: mean of each column over one window, from the model's own historical run (to 2014) joined to
    its scenario run (from 2015) where the window crosses 2014; windows with 15 years or more.
    """
    part = table.filter(
        pl.col("year").is_between(first, last),
        ((pl.col("experiment") == "historical") & (pl.col("year") <= BASE[1])) | (pl.col("experiment") == experiment),
    )
    grouped = part.group_by("ISO", "model").agg(pl.len().alias("years"), *[pl.col(c).mean() for c in columns])
    return grouped.filter(pl.col("years") >= 15).drop("years")


def case_for(year: int, ssp: int, method: str = "delta") -> dict:
    """
    The case of ``project.py``'s kind for a target year and SSP: storm warming, rain and drought changes by model.

    ``delta`` (default): the observed 1981-2023 weather is conditions of 2023 and is moved by the CMIP6 change from the
    20-year window centred on 2023 to the one centred on ``year`` (the same model and pathway), so 2023 is the observed
    weather. ``window``: the observed weather moved by the change from 1995-2014 to the window (the 1 Dec method; it
    makes today's observed years and a future window differ by more than climate change).
    """
    if method == "delta":
        return delta_case(year, ssp)
    experiment = SCENARIOS[ssp]
    first, last, held = window_of(year)
    base = pl.read_csv(EMULATOR / "baselines.csv")
    offset, storm_base = base["warming_1995_2014"][0], base["warming_storm_years_1981_2025"][0]
    warming = (
        pl.read_parquet(WARMING_YEARLY)
        .filter(pl.col("experiment") == experiment, pl.col("year").is_between(first, last))
        .group_by("model")
        .agg(pl.col("anomaly").mean())
    )
    level = float(warming["anomaly"].median()) + offset
    era5 = (
        pl.read_parquet(COUNTRY_TABLE)
        .filter(pl.col("year").is_between(*ERA5_BASELINE))
        .group_by("ISO")
        .agg(era5_mean=pl.col("rx5day_popmean").mean(), era5_sd=pl.col("rx5day_popmean").std())
    )
    rain = (
        changes(pl.read_parquet(RAIN_YEARLY), experiment, first, last, ["rx5day"])
        .join(era5, on="ISO")
        .with_columns(rel_change_mean=pl.col("rx5day") / pl.col("rx5day_then") - 1)
        .with_columns(dz=pl.col("era5_mean") * pl.col("rel_change_mean") / pl.col("era5_sd"))
        .select("ISO", "model", "dz", "rel_change_mean")
    )
    spi = None  # the loss curves do not use drought; filled once the monthly rain years are built
    if SPI_YEARLY.exists():
        spi = changes(pl.read_parquet(SPI_YEARLY), experiment, first, last, ["spi3_min", "spi12_min"]).select(
            "ISO",
            "model",
            d3=pl.col("spi3_min") - pl.col("spi3_min_then"),
            d12=pl.col("spi12_min") - pl.col("spi12_min_then"),
        )
    return {
        "case": f"SSP{ssp} {year}",
        "year": year,
        "ssp": ssp,
        "window": f"{first}-{last}",
        "window_held_at_2081_2100": held,
        "warming": level,
        "warming_models": warming.height,
        "storm_warming": level - storm_base,
        "rain": rain,
        "spi": spi,
    }


def delta_case(year: int, ssp: int) -> dict:
    """``case_for`` by the delta method; for ``year`` = 2023 every change is zero."""
    experiment = SCENARIOS[ssp]
    first, last, held = window_of(max(year, FIRST_TARGET))
    if year == NOW:
        first, last, held = NOW - 9, NOW + 10, False
    ref_first, ref_last = NOW - 9, NOW + 10
    warming_table = pl.read_parquet(WARMING_YEARLY).filter(pl.col("experiment") == experiment)
    ahead = (
        warming_table.filter(pl.col("year").is_between(first, last)).group_by("model").agg(a=pl.col("anomaly").mean())
    )
    now = (
        warming_table.filter(pl.col("year").is_between(ref_first, ref_last))
        .group_by("model")
        .agg(n=pl.col("anomaly").mean())
    )
    change = ahead.join(now, on="model").with_columns(delta=pl.col("a") - pl.col("n"))
    base = pl.read_csv(EMULATOR / "baselines.csv")
    level = float(ahead["a"].median()) + base["warming_1995_2014"][0]
    era5 = (
        pl.read_parquet(COUNTRY_TABLE)
        .filter(pl.col("year").is_between(*ERA5_BASELINE))
        .group_by("ISO")
        .agg(era5_mean=pl.col("rx5day_popmean").mean(), era5_sd=pl.col("rx5day_popmean").std())
    )

    def moved(path: Path, columns: list[str]) -> pl.DataFrame:
        table = pl.read_parquet(path)
        then = window_means(table, experiment, ref_first, ref_last, columns).rename({c: f"{c}_now" for c in columns})
        return window_means(table, experiment, first, last, columns).join(then, on=["ISO", "model"])

    rain = (
        moved(RAIN_YEARLY, ["rx5day"])
        .join(era5, on="ISO")
        .with_columns(rel_change_mean=pl.col("rx5day") / pl.col("rx5day_now") - 1)
        .with_columns(dz=pl.col("era5_mean") * pl.col("rel_change_mean") / pl.col("era5_sd"))
        .select("ISO", "model", "dz", "rel_change_mean")
    )
    spi = None
    if SPI_YEARLY.exists():
        spi = moved(SPI_YEARLY, ["spi3_min", "spi12_min"]).select(
            "ISO",
            "model",
            d3=pl.col("spi3_min") - pl.col("spi3_min_now"),
            d12=pl.col("spi12_min") - pl.col("spi12_min_now"),
        )
    return {
        "case": f"SSP{ssp} {year}",
        "year": year,
        "ssp": ssp,
        "window": f"{first}-{last}",
        "window_held_at_2081_2100": held,
        "warming": level,
        "warming_models": change.height,
        "storm_warming": float(change["delta"].median()),
        "baseline_window": f"{ref_first}-{ref_last}",
        "method": "delta",
        "rain": rain,
        "spi": spi,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    {"rain": build_rain, "warming": build_warming, "drought": build_drought}[sys.argv[1]]()
