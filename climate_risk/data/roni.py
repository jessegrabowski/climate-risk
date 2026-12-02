from pathlib import Path

import polars as pl

from climate_risk.data.cache import builder_fingerprint, cached, polars_parquet
from climate_risk.data.fetch import fetch
from climate_risk.data.frequency import MONTHS_PER_PERIOD
from climate_risk.data.source import DataSource

RONI = DataSource(
    url="https://cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt",
    filename="RONI.ascii.txt",
    license="public domain (U.S. Government work, 17 U.S.C. 105)",
    citation=(
        "NOAA Climate Prediction Center, Relative Oceanic Niño Index (RONI), "
        "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni. Method: van Oldenborgh, G. J. et al. "
        "(2021), Defining El Niño indices in a warming climate. Environmental Research Letters 16, 044003. "
        "https://doi.org/10.1088/1748-9326/abe9ed"
    ),
    retrieved="2026-12-01",
)

# A season is named by its three months and is dated to the middle one. CPC labels each season with the year of
# that middle month (DJF 1950 is centered on January 1950, NDJ 1950 on December 1950), so the year needs no shift.
SEASON_CENTER_MONTH = {
    season: month
    for month, season in enumerate(
        ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"], start=1
    )
}


def transform_roni(raw: pl.DataFrame) -> pl.DataFrame:
    """
    Date each three-month season to the first day of its center month.

    Parameters
    ----------
    raw : DataFrame
        The published table, carrying ``SEAS`` (season), ``YR`` and ``ANOM`` columns.

    Returns
    -------
    roni : DataFrame
        One row per season, with ``Date`` and ``roni`` in degrees C, sorted by date.
    """
    return raw.select(
        pl.date(
            pl.col("YR").cast(pl.Int32),
            pl.col("SEAS").replace_strict(SEASON_CENTER_MONTH, return_dtype=pl.Int8),
            1,
        ).alias("Date"),
        pl.col("ANOM").cast(pl.Float64).alias("roni"),
    ).sort("Date")


def annual_roni(seasonal: pl.DataFrame) -> pl.DataFrame:
    """
    Summarize the seasons centered in each calendar year.

    A year missing a season is dropped, so a part-year is never read as a quiet one.

    Parameters
    ----------
    seasonal : DataFrame
        One row per season, as :func:`load_roni_data` returns it.

    Returns
    -------
    annual : DataFrame
        One row per complete year, dated to its first day, with ``roni_annual_mean`` and ``roni_peak``, the
        seasonal value furthest from zero with its sign kept. Sorted by date.
    """
    return (
        seasonal.sort("Date")
        .group_by(pl.col("Date").dt.truncate("1y"))
        .agg(
            pl.col("roni").mean().alias("roni_annual_mean"),
            pl.col("roni").get(pl.col("roni").abs().arg_max()).alias("roni_peak"),
            pl.len().alias("seasons"),
        )
        .filter(pl.col("seasons") == MONTHS_PER_PERIOD["annual"])
        .drop("seasons")
        .sort("Date")
    )


def load_roni_data(cache_dir: Path, *, force_reload: bool = False) -> pl.DataFrame:
    """
    Load NOAA CPC's Relative Oceanic Niño Index, one value per overlapping three-month season.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again and rebuild the cache rather than reading it. Default False. CPC revises recent seasons, so
        a new download can differ in its last few rows.

    Returns
    -------
    roni : DataFrame
        One row per season, with ``Date`` (first day of the season's center month) and ``roni`` in degrees C.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.roni import annual_roni, load_roni_data

        annual = annual_roni(load_roni_data(Path("data")))
    """

    def build() -> pl.DataFrame:
        # Fetching inside the builder keeps a warm cache from reaching the network.
        raw = fetch(RONI, cache_dir, force=force_reload)
        header, *rows = (line.split() for line in raw.read_text().splitlines() if line.strip())

        return transform_roni(pl.DataFrame(rows, schema=header, orient="row"))

    reading = builder_fingerprint(build, transform_roni, SEASON_CENTER_MONTH)

    return cached(cache_dir, "roni", build, polars_parquet(), params={"reading": reading}, force=force_reload)
