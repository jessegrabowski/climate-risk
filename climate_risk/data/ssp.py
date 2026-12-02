import logging

from collections.abc import Mapping
from pathlib import Path

import polars as pl

from climate_risk.data.source import ManualSource

_log = logging.getLogger(__name__)

SSP_BASIC_ELEMENTS = ManualSource(
    filename="ssp_basic_drivers_release_3.2_full.xlsx",
    homepage="https://data.ece.iiasa.ac.at/ssp/",
    license=(
        "IIASA SSP database terms of use: free for research with citation. Redistribution of substantial parts of the "
        "data is restricted, so the file and tables cut from it do not belong in a repository."
    ),
    citation=(
        'IIASA "SSP Basic Elements" release 3.2 (May 2025). Population: IIASA-WiC POP 2025 (KC et al.). GDP per '
        "capita: OECD ENV-Growth 2025. Cite the IIASA SSP database page for the release."
    ),
    retrieved="2026-12-02",
    sha256="2d327d71895e4685d750633aaaef2b7f088d30159975129c94c698ed9f5b829b",
)

SHEET = "data"
KEY_COLUMNS = ("Model", "Scenario", "Region", "Variable", "Unit")

# The (model, variable, unit) of a row of the workbook, and the name its values get here. The workbook also holds the
# population by age, sex and schooling, and the GDP in three other price years, which are left out.
SERIES = {
    ("IIASA-WiC POP 2025", "Population", "million"): "population",
    ("OECD ENV-Growth 2025", "GDP|PPP [per capita]", "USD_2017/yr"): "gdp_per_capita",
}

# Where the database spells a country differently from the usual boundary-file name (GADM ``NAME_0``).
DATABASE_SPELLING = {
    "BRN": "Brunei Darussalam",
    "COG": "Congo",
    "LAO": "Laos",
    "MEX": "Mexico",
    "RUS": "Russian Federation",
    "STP": "Sao Tome and Principe",
    "SWZ": "Eswatini",
    "VIR": "United States Virgin Islands",
    "VNM": "Viet Nam",
}


def database_names(boundary_names: Mapping[str, str]) -> dict[str, str]:
    """
    Give each country the name the database uses, from the names a boundary file uses.

    Parameters
    ----------
    boundary_names : Mapping
        Country name by ISO 3166-1 alpha-3 code, as in the ``NAME_0`` column of GADM.

    Returns
    -------
    names : dict
        The same countries, with the names that the database spells differently corrected.
    """
    return {iso: DATABASE_SPELLING.get(iso, name) for iso, name in boundary_names.items()}


def transform_ssp_paths(raw: pl.DataFrame, names: Mapping[str, str]) -> pl.DataFrame:
    """
    Take the population and income per head of the wanted countries from the workbook's sheet, one row per value.

    Parameters
    ----------
    raw : DataFrame
        The ``data`` sheet, with the columns of ``KEY_COLUMNS`` and then one column per year, labeled by the year.
    names : Mapping
        The database's name of each wanted country, by ISO 3166-1 alpha-3 code. Regions not named here, such as the
        world and the continents, are skipped.

    Returns
    -------
    paths : DataFrame
        Columns ``ISO``, ``scenario``, ``quantity``, ``year`` and ``value``, sorted. ``quantity`` is ``population`` in
        millions of people or ``gdp_per_capita`` in 2017 US dollars per year at purchasing power parity, and the
        scenarios are ``Historical Reference`` and ``SSP1`` to ``SSP5``. A year with no value is dropped.
    """
    missing = sorted(set(KEY_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"The `{SHEET}` sheet is missing {missing}; the release may have renamed them")

    series = pl.DataFrame(
        [(*key, quantity) for key, quantity in SERIES.items()],
        schema=["Model", "Variable", "Unit", "quantity"],
        orient="row",
    )
    countries = pl.DataFrame({"Region": list(names.values()), "ISO": list(names)})
    years = [column for column in raw.columns if column not in KEY_COLUMNS]

    return (
        raw.join(series, on=["Model", "Variable", "Unit"])
        .join(countries, on="Region")
        .unpivot(index=["ISO", "Scenario", "quantity"], on=years, variable_name="year", value_name="value")
        .drop_nulls("value")
        .select(
            "ISO",
            pl.col("Scenario").alias("scenario"),
            "quantity",
            pl.col("year").cast(pl.Int64),
            pl.col("value").cast(pl.Float64),
        )
        .sort("ISO", "scenario", "quantity", "year")
    )


def load_ssp_paths(cache_dir: Path, names: Mapping[str, str]) -> pl.DataFrame:
    """
    Load the SSP paths of population and income per head for the countries in ``names``.

    The workbook is downloaded by hand from the IIASA database page and placed in ``cache_dir``. Until it is there,
    this raises with the license and the exact path it wants. The release is pinned by its SHA-256, so a reissue
    under the same name raises with the hash it found.

    Parameters
    ----------
    cache_dir : Path
        Directory holding the workbook.
    names : Mapping
        The database's name of each wanted country, by ISO 3166-1 alpha-3 code. :func:`database_names` corrects the
        names of a boundary file.

    Returns
    -------
    paths : DataFrame
        See :func:`transform_ssp_paths`.

    Raises
    ------
    ValueError
        If a wanted country has no values.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.ssp import database_names, load_ssp_paths

        paths = load_ssp_paths(Path("data"), database_names({"THA": "Thailand"}))
    """
    path = SSP_BASIC_ELEMENTS.require(cache_dir)
    _log.info(f"Reading the SSP basic elements from {path}")
    # Every year column holds numbers, but the first rows of some are empty, so the sheet is read in full to type them.
    raw = pl.read_excel(path, sheet_name=SHEET, infer_schema_length=None)
    paths = transform_ssp_paths(raw, names)
    if lacking := sorted(set(names) - set(paths["ISO"].unique())):
        raise ValueError(f"No SSP values for {lacking}; check the names against the database's region list")

    return paths
