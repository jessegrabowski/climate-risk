from pathlib import Path

import polars as pl

from climate_risk.data.cache import builder_fingerprint, cached, polars_parquet
from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

RELEASE = "v1.2"

# The release's data file, at the tag that pins it. It is the same file as on Dryad, whose downloads need a token.
HARVESTSTAT = DataSource(
    url=(
        f"https://raw.githubusercontent.com/HarvestStat/HarvestStat-Africa/{RELEASE}/public/"
        f"hvstat_africa_data_{RELEASE}.csv"
    ),
    filename=f"hvstat_africa_data_{RELEASE}.csv",
    license=(
        "CC0 1.0 on Dryad (https://doi.org/10.5061/dryad.vq83bk42w); MIT in the GitHub repository this file is "
        "fetched from"
    ),
    citation=(
        "Lee, D., Anderson, W., Chen, X. et al. (2025). HarvestStat Africa - Harmonized Subnational Crop Statistics "
        "for Sub-Saharan Africa. Scientific Data 12, 690, https://doi.org/10.1038/s41597-025-05001-z. Data: Dryad, "
        "https://doi.org/10.5061/dryad.vq83bk42w"
    ),
    retrieved="2026-12-09",
)

INTEGER_COLUMNS = ("planting_year", "planting_month", "harvest_year", "harvest_month", "qc_flag")
FLOAT_COLUMNS = ("area", "production", "yield")


def transform_harveststat(raw: pl.DataFrame) -> pl.DataFrame:
    """
    Type the columns of the HarvestStat Africa data file, read as text.

    Parameters
    ----------
    raw : DataFrame
        ``hvstat_africa_data_v1.2.csv``, every column read as a string and an empty field as null.

    Returns
    -------
    records : DataFrame
        One row per unit, product, season, production system and harvest, under the file's own column names.
        ``area`` is in hectares, ``production`` in metric tonnes and ``yield`` in tonnes per hectare, each null where
        the source reported none. The years, months and ``qc_flag`` are integers. ``qc_flag`` is 0 for no flag, 1
        for an outlier and 2 for low variance. ``fnid`` is the FEWS NET unit, ``country_code`` the ISO 3166-1
        alpha-2 code, and ``admin_2`` is the string ``none`` for a unit at the first level.
    """
    return raw.with_columns(
        *(pl.col(column).cast(pl.Int64) for column in INTEGER_COLUMNS),
        *(pl.col(column).cast(pl.Float64) for column in FLOAT_COLUMNS),
    )


def load_harveststat(cache_dir: Path, *, force_reload: bool = False) -> pl.DataFrame:
    """
    Load HarvestStat Africa's harmonized subnational crop statistics for every country it covers.

    The data file, about 25 MB, is downloaded into ``cache_dir`` on first use, and the frame read from it is cached
    beside it.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again and rebuild the cache rather than reading it. Default False.

    Returns
    -------
    records : DataFrame
        See :func:`transform_harveststat`.

    Examples
    --------
    Load the statistics and keep Zambia's maize:

    .. code-block:: python

        from pathlib import Path

        import polars as pl

        from climate_risk.data.harveststat import load_harveststat

        records = load_harveststat(Path("data"))
        maize = records.filter(pl.col("country_code") == "ZM", pl.col("product") == "Maize")
    """

    def build() -> pl.DataFrame:
        # Fetching inside the builder keeps a warm cache from reaching the network.
        path = fetch(HARVESTSTAT, cache_dir, force=force_reload)
        return transform_harveststat(pl.read_csv(path, infer_schema=False))

    reading = builder_fingerprint(build, transform_harveststat, HARVESTSTAT, INTEGER_COLUMNS, FLOAT_COLUMNS)

    return cached(cache_dir, "harveststat", build, polars_parquet(), params={"reading": reading}, force=force_reload)
