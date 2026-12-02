from pathlib import Path

import polars as pl

from climate_risk.data.cache import builder_fingerprint, cached, polars_parquet
from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

FIRST_YEAR = 1981
LAST_YEAR = 2025
MIN_MAGNITUDE = 6.0
MAX_DEPTH_KM = 70

COMCAT_LARGE_SHALLOW = DataSource(
    url=(
        "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&eventtype=earthquake&orderby=time-asc"
        f"&starttime={FIRST_YEAR}-01-01&endtime={LAST_YEAR + 1}-01-01"
        f"&minmagnitude={MIN_MAGNITUDE}&maxdepth={MAX_DEPTH_KM}"
    ),
    filename=f"usgs_comcat_m{MIN_MAGNITUDE:g}_depth{MAX_DEPTH_KM}_{FIRST_YEAR}_{LAST_YEAR}.csv",
    license="U.S. public domain (USGS-authored data); contributing networks are credited in the catalog",
    citation=(
        "U.S. Geological Survey, Earthquake Hazards Program, Advanced National Seismic System (ANSS) Comprehensive "
        "Catalog (ComCat), https://doi.org/10.5066/F7MS3QZH."
    ),
    retrieved="2026-11-27",
)

# The service returns more than twenty columns. Reading only these keeps a type change in one of the others, such as a
# station count turning fractional deep in the file, from failing the read.
COMCAT_COLUMNS = ["id", "time", "latitude", "longitude", "depth", "mag", "magType"]


def transform_comcat(raw: pl.DataFrame) -> pl.DataFrame:
    """
    Keep one row per earthquake with its time, place, depth and magnitude.

    Parameters
    ----------
    raw : DataFrame
        The service's CSV: ``id``, ``time`` (ISO 8601, UTC), ``latitude``, ``longitude``, ``depth`` (km), ``mag`` and
        ``magType``.

    Returns
    -------
    events : DataFrame
        ``id``, ``time``, ``date``, ``year``, ``latitude``, ``longitude``, ``depth_km``, ``magnitude`` and
        ``magnitude_type``, sorted by time.
    """
    time = pl.col("time").str.to_datetime(time_zone="UTC")
    events = raw.select(
        "id",
        time.alias("time"),
        time.dt.date().alias("date"),
        time.dt.year().cast(pl.Int64).alias("year"),
        pl.col("latitude").cast(pl.Float64),
        pl.col("longitude").cast(pl.Float64),
        pl.col("depth").cast(pl.Float64).alias("depth_km"),
        pl.col("mag").cast(pl.Float64).alias("magnitude"),
        pl.col("magType").alias("magnitude_type"),
    ).sort("time", "id")
    if events["id"].n_unique() != events.height:
        raise ValueError("The catalog lists an earthquake id more than once.")

    return events


def load_comcat_earthquakes(cache_dir: Path, *, force_reload: bool = False) -> pl.DataFrame:
    """
    Load earthquakes of magnitude 6.0 or more, no deeper than 70 km, 1981 to 2025.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again and rebuild the cache rather than reading it. Default False. USGS revises the catalog, so a
        new download can differ.

    Returns
    -------
    events : DataFrame
        See :func:`transform_comcat`.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.usgs import load_comcat_earthquakes

        events = load_comcat_earthquakes(Path("data"))
    """

    def build() -> pl.DataFrame:
        # Fetching inside the builder keeps a warm cache from reaching the network.
        raw = fetch(COMCAT_LARGE_SHALLOW, cache_dir, force=force_reload)

        return transform_comcat(pl.read_csv(raw, columns=COMCAT_COLUMNS))

    reading = builder_fingerprint(build, transform_comcat, COMCAT_LARGE_SHALLOW, COMCAT_COLUMNS)

    return cached(
        cache_dir, "comcat_earthquakes", build, polars_parquet(), params={"reading": reading}, force=force_reload
    )
