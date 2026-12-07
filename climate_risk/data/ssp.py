from pathlib import Path

import polars as pl

from climate_risk.data.cache import builder_fingerprint, cached, polars_parquet
from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

SSP_BASIC_ELEMENTS = DataSource(
    url="https://files.ece.iiasa.ac.at/ssp/downloads/ssp_basic_drivers_release_3.2_full.xlsx",
    filename="ssp_basic_drivers_release_3.2_full.xlsx",
    license=(
        "IIASA license adapted from CC BY 4.0, https://ssp.apps.ece.iiasa.ac.at/license. Parts of the data and figures "
        "made from it may be shared. Reproducing a substantial portion of the data is prohibited."
    ),
    citation=(
        'IIASA "SSP Basic Elements" release 3.2 (2025). Population: KC, S. et al. (2024), IIASA Working Paper '
        "WP-24-003, https://doi.org/10.5281/zenodo.7767425. GDP per head: Dellink, R. et al. (2025), OECD ENV-Growth."
    ),
    retrieved="2026-12-04",
)

SHEET = "data"
KEY_COLUMNS = ("Model", "Scenario", "Region", "Variable", "Unit")

# The (model, variable, unit) of the rows kept. The workbook also holds the population by age, sex and schooling, and
# the GDP in three other price years.
SERIES = (
    ("IIASA-WiC POP 2025", "Population", "million"),
    ("OECD ENV-Growth 2025", "GDP|PPP [per capita]", "USD_2017/yr"),
)


def transform_ssp_paths(raw: pl.DataFrame) -> pl.DataFrame:
    """
    Take the population and income per head of every region from the workbook's sheet, one row per value.

    Parameters
    ----------
    raw : DataFrame
        The ``data`` sheet, with the columns of ``KEY_COLUMNS`` and then one column per year, labeled by the year.

    Returns
    -------
    paths : DataFrame
        The columns of ``KEY_COLUMNS`` as published, then ``year`` and ``value``, sorted by region, scenario, variable
        and year. ``Variable`` is ``Population``, in millions of people, or ``GDP|PPP [per capita]``, in 2017 US
        dollars per year at purchasing power parity. The scenarios are ``Historical Reference`` and ``SSP1`` to
        ``SSP5``. A year with no value is dropped.
    """
    series = pl.DataFrame(SERIES, schema=["Model", "Variable", "Unit"], orient="row")
    years = [column for column in raw.columns if column not in KEY_COLUMNS]

    return (
        raw.join(series, on=["Model", "Variable", "Unit"], how="semi")
        .unpivot(index=list(KEY_COLUMNS), on=years, variable_name="year", value_name="value")
        .drop_nulls("value")
        .with_columns(pl.col("year").cast(pl.Int64), pl.col("value").cast(pl.Float64))
        .sort("Region", "Scenario", "Variable", "year")
    )


def load_ssp_paths(cache_dir: Path, *, force_reload: bool = False) -> pl.DataFrame:
    """
    Load the SSP paths of population and income per head for every region of the database.

    The workbook, about 62 MB, is downloaded from IIASA into ``cache_dir`` on first use, and the frame read from it is
    cached beside it.

    Parameters
    ----------
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download again and rebuild the cache rather than reading it. Default False.

    Returns
    -------
    paths : DataFrame
        See :func:`transform_ssp_paths`.

    Examples
    --------
    Load the paths and keep two countries, under the names the database gives them:

    .. code-block:: python

        from pathlib import Path

        import polars as pl

        from climate_risk.data.ssp import load_ssp_paths

        paths = load_ssp_paths(Path("data")).filter(pl.col("Region").is_in(["Laos", "Viet Nam"]))
    """

    def build() -> pl.DataFrame:
        # Fetching inside the builder keeps a warm cache from reaching the network.
        workbook = fetch(SSP_BASIC_ELEMENTS, cache_dir, force=force_reload)
        # Every year column holds numbers, but the first rows of some are empty, so the sheet is read in full to type
        # them.
        return transform_ssp_paths(pl.read_excel(workbook, sheet_name=SHEET, infer_schema_length=None))

    reading = builder_fingerprint(build, transform_ssp_paths, SSP_BASIC_ELEMENTS, SHEET, KEY_COLUMNS, SERIES)

    return cached(cache_dir, "ssp_paths", build, polars_parquet(), params={"reading": reading}, force=force_reload)
