import logging

from pathlib import Path

import geopandas as gpd
import pandas as pd
import polars as pl
import xarray as xr

from climate_risk.data.cache import builder_fingerprint, cached, pandas_parquet, polars_parquet
from climate_risk.data.fetch import fetch
from climate_risk.data.frequency import MONTHS_PER_PERIOD
from climate_risk.data.source import DataSource
from climate_risk.data_functions.shapefiles_data_loader import load_shapefile
from climate_risk.geo.crs import GEOGRAPHIC_CRS
from climate_risk.geo.raster import CellGrid, locate_boxes

_log = logging.getLogger(__name__)

HADCRUT = DataSource(
    url="https://crudata.uea.ac.uk/cru/data/temperature/HadCRUT.5.0.2.0.analysis.anomalies.ensemble_mean.nc",
    filename="HadCRUT.5.0.2.0.analysis.anomalies.ensemble_mean.nc",
    license="Open Government License v3",
    citation=(
        "HadCRUT.5.0.2.0 analysis anomalies, ensemble mean, obtained from "
        "https://www.metoffice.gov.uk/hadobs/hadcrut5 and \u00a9 British Crown Copyright, Met Office, "
        "provided under an Open Government License."
    ),
    retrieved="2026-08-05",
)

# The UEA mirror serves the gridded fields but not the summary series, so this one comes from the Met Office.
HADCRUT_GLOBAL_MONTHLY = DataSource(
    url=(
        "https://www.metoffice.gov.uk/hadobs/hadcrut5/data/HadCRUT.5.0.2.0/analysis/diagnostics/"
        "HadCRUT.5.0.2.0.analysis.summary_series.global.monthly.nc"
    ),
    filename="HadCRUT.5.0.2.0.analysis.summary_series.global.monthly.nc",
    license="Open Government License v3",
    citation=(
        "HadCRUT.5.0.2.0 global monthly summary series, obtained from "
        "https://www.metoffice.gov.uk/hadobs/hadcrut5 and \u00a9 British Crown Copyright, Met Office, "
        "provided under an Open Government License."
    ),
    retrieved="2026-12-01",
)

# The gridded record starts long before the panel does, and the early years are sparse.
FIRST_PANEL_YEAR = 1959

WORLD_COLUMNS = {
    "ISO_A3": "country_code",
    "FORMAL_EN": "country",
    "CONTINENT": "continent",
    "REGION_UN": "region",
}


def transform_hadcrut(temperatures: pd.DataFrame, world: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Average gridded temperature anomalies to one value per country and year.

    Parameters
    ----------
    temperatures : DataFrame
        Gridded anomalies with ``latitude``, ``longitude``, ``time`` and ``tas_mean`` columns.
    world : GeoDataFrame
        Country boundaries, carrying the columns named in ``WORLD_COLUMNS``.

    Returns
    -------
    anomalies : DataFrame
        One row per country and year, indexed by ``ISO`` and ``year``.
    """
    located = gpd.GeoDataFrame(
        temperatures,
        geometry=gpd.points_from_xy(temperatures["longitude"], temperatures["latitude"]),
        crs=GEOGRAPHIC_CRS,
    )
    within_a_country = located.sjoin(world.rename(columns=WORLD_COLUMNS), how="inner", predicate="intersects")

    annual = within_a_country.assign(year=lambda x: pd.to_datetime(x["time"].dt.year.astype(str), format="%Y"))

    return (
        annual.pivot_table(values="tas_mean", index=["country_code", "year"], aggfunc="mean")
        .reset_index()
        .rename(columns={"country_code": "ISO"})
        .query(f"year > {FIRST_PANEL_YEAR}")
        .set_index(["ISO", "year"])
    )


def load_hadcrut_data(cache_dir: Path, *, force_reload: bool = False, repair_ISO_codes: bool = True) -> pd.DataFrame:
    """
    Load HadCRUT5 gridded temperature anomalies, averaged onto countries.

    The gridded record is joined to the world boundaries, so this also pulls the world shapefile
    into the cache on a cold run.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again and rebuild the cache rather than reading it. Default False.
    repair_ISO_codes : bool, optional
        Correct the ISO codes on the world boundaries before the join. Default True.

    Returns
    -------
    anomalies : DataFrame
        One row per country and year, indexed by ``ISO`` and ``year``.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk import load_hadcrut_data

        anomalies = load_hadcrut_data(Path("data"))
    """

    def build() -> pd.DataFrame:
        raw = fetch(HADCRUT, cache_dir, force=force_reload)

        _log.info("Reading gridded HadCRUT anomalies")
        gridded = xr.open_dataset(raw)["tas_mean"].to_dataframe().reset_index()
        world = load_shapefile("world", cache_dir, force_reload=force_reload, repair_ISO_codes=repair_ISO_codes)

        return transform_hadcrut(gridded, world)

    reading = builder_fingerprint(build, transform_hadcrut, WORLD_COLUMNS, FIRST_PANEL_YEAR)

    return cached(
        cache_dir,
        "hadcrut",
        build,
        pandas_parquet(),
        params={"repaired_iso": repair_ISO_codes, "reading": reading},
        force=force_reload,
    )


def annual_anomalies(monthly: xr.DataArray) -> xr.DataArray:
    """
    Average monthly anomalies over each calendar year, keeping a year only where all twelve months are reported.

    Parameters
    ----------
    monthly : DataArray
        Anomalies along a ``time`` dimension of monthly timestamps, over any other dimensions.

    Returns
    -------
    annual : DataArray
        The same anomalies along ``year``, missing wherever a month of the year is.
    """
    by_year = monthly.groupby("time.year")

    return by_year.mean().where(by_year.count() == MONTHS_PER_PERIOD["annual"])


def temperature_on_cells(grid: CellGrid, cache_dir: Path, *, force_reload: bool = False) -> pd.DataFrame:
    """
    Read HadCRUT5's annual temperature anomaly at every grid cell, cached against the grid.

    Each cell takes the 5-degree box holding its center, a center on an edge going to the box above it.

    Parameters
    ----------
    grid : CellGrid
        The lattice to read onto.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again and rebuild the cache rather than reading it. Default False.

    Returns
    -------
    anomalies : DataFrame
        One row per cell and year, with ``cell_id``, ``year`` and ``tas_mean`` in degrees relative to
        1961 to 1990, missing in a year where the box lacks a month.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.hadcrut import temperature_on_cells

        anomalies = temperature_on_cells(grid, Path("data"))
    """

    def build() -> pd.DataFrame:
        # Fetching inside the builder keeps a warm cache from reaching the network.
        raw = fetch(HADCRUT, cache_dir, force=force_reload)
        with xr.open_dataset(raw) as gridded:
            box_rows, box_columns = (
                locate_boxes(
                    grid.cells[coordinate].to_numpy(),
                    gridded[axis].to_numpy(),
                    float(gridded[f"{axis}_bnds"][0, 1] - gridded[f"{axis}_bnds"][0, 0]),
                )
                for axis, coordinate in (("latitude", "lat"), ("longitude", "lon"))
            )
            at_cells = annual_anomalies(gridded["tas_mean"]).isel(
                latitude=xr.DataArray(box_rows, dims="cell"),
                longitude=xr.DataArray(box_columns, dims="cell"),
            )

            return (
                at_cells.assign_coords(cell_id=("cell", grid.cells["cell_id"].to_numpy()))
                .swap_dims(cell="cell_id")
                .drop_vars(["latitude", "longitude", "realization"], errors="ignore")
                .to_dataframe()
                .reset_index()[["cell_id", "year", "tas_mean"]]
            )

    return cached(
        cache_dir,
        "temperature_on_cells",
        build,
        pandas_parquet(),
        params={
            "grid": grid.fingerprint,
            "reading": builder_fingerprint(build, annual_anomalies, locate_boxes, HADCRUT),
        },
        force=force_reload,
    )


def transform_global_temperature(raw: xr.Dataset) -> pl.DataFrame:
    """
    Date each month's best-estimate global anomaly to the first day of the month.

    Parameters
    ----------
    raw : Dataset
        The published summary series, with ``tas_mean`` over ``time``, one step per month.

    Returns
    -------
    series : DataFrame
        One row per month, with ``Date`` and ``gmst`` in degrees C relative to 1961 to 1990, sorted by date.
    """
    return (
        pl.DataFrame({"Date": raw["time"].to_numpy(), "gmst": raw["tas_mean"].to_numpy().astype("float64")})
        .with_columns(pl.col("Date").dt.month_start().dt.date())
        .sort("Date")
    )


def load_global_temperature(cache_dir: Path, *, force_reload: bool = False) -> pl.DataFrame:
    """
    Load HadCRUT5's global monthly mean surface temperature anomaly.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again and rebuild the cache rather than reading it. Default False.

    Returns
    -------
    series : DataFrame
        See :func:`transform_global_temperature`. The last year holds only the months published when the file was
        built, so an annual mean over it needs the caller's decision.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.hadcrut import load_global_temperature

        gmst = load_global_temperature(Path("data"))
    """

    def build() -> pl.DataFrame:
        # Fetching inside the builder keeps a warm cache from reaching the network.
        raw = fetch(HADCRUT_GLOBAL_MONTHLY, cache_dir, force=force_reload)
        with xr.open_dataset(raw) as published:
            return transform_global_temperature(published)

    reading = builder_fingerprint(build, transform_global_temperature, HADCRUT_GLOBAL_MONTHLY)

    return cached(
        cache_dir, "global_temperature", build, polars_parquet(), params={"reading": reading}, force=force_reload
    )
