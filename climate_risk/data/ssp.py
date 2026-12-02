"""
Official SSP country paths of population and GDP per capita ("SSP Basic Elements", release 3.2, IIASA).

Population is by IIASA-WiC (KC et al.) and GDP per capita (PPP, USD 2017) by OECD ENV-Growth 2025. The file is a public
download without a login, but the licence restricts redistribution of substantial parts of the data, so it is placed
in the cache by the user and neither the file nor tables cut from it belong in git. The loader reads it and
states the licence; it does not download it.
"""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import openpyxl
import polars as pl

from climate_risk.data.source import ManualSource

SSP_FILE_URL = "https://files.ece.iiasa.ac.at/ssp/downloads/ssp_basic_drivers_release_3.2_full.xlsx"

SSP_BASIC_ELEMENTS = ManualSource(
    filename="ssp_basic_drivers_release_3.2_full.xlsx",
    homepage="https://data.ece.iiasa.ac.at/ssp/",
    license=(
        "IIASA SSP database terms of use: free for research with citation; redistribution of substantial parts of the "
        "data is restricted, so do not commit the file or tables cut from it."
    ),
    citation=(
        'IIASA "SSP Basic Elements" release 3.2 (May 2025). Population: IIASA-WiC POP 2025 (KC et al.). GDP per '
        "capita: OECD ENV-Growth 2025. Cite the IIASA SSP database page for the release."
    ),
    retrieved="2026-12-01",
)

# (model, variable, unit) of a row of the workbook, and the name its values get here.
SERIES = {
    ("IIASA-WiC POP 2025", "Population", "million"): "population",
    ("OECD ENV-Growth 2025", "GDP|PPP [per capita]", "USD_2017/yr"): "gdp_per_capita",
}

# Where the database spells a country differently from the usual boundary-file name (GADM ``NAME_0``) or from the
# short name of a place.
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

FIRST_YEAR_COLUMN = 5  # columns before it: model, scenario, region, variable, unit


def database_names(boundary_names: Mapping[str, str]) -> dict[str, str]:
    """The database's name of each country by ISO3: ``boundary_names`` (ISO3 to name), corrected where they differ."""
    return dict(boundary_names) | DATABASE_SPELLING


def parse_rows(rows: Iterable[tuple[Any, ...]], names: Mapping[str, str]) -> pl.DataFrame:
    """
    Long table of the workbook's rows for the series in :data:`SERIES` and the countries in ``names``.

    Parameters
    ----------
    rows : iterable of tuple
        The sheet's rows, header first: model, scenario, region, variable, unit, then one column per year.
    names : mapping of str to str
        The database's name of each wanted country, by ISO3. Regions not named here (the world, continents) are skipped.

    Returns
    -------
    table : polars.DataFrame
        Columns ISO, scenario, quantity, year, value.
    """
    cells = iter(rows)
    years = [(k, int(label)) for k, label in enumerate(next(cells)) if k >= FIRST_YEAR_COLUMN]
    isos = {name: iso for iso, name in names.items()}
    out = []
    for row in cells:
        model, scenario, region, variable, unit = row[:FIRST_YEAR_COLUMN]
        quantity = SERIES.get((model, variable, unit))
        if quantity is None or region not in isos:
            continue
        out += [
            {"ISO": isos[region], "scenario": scenario, "quantity": quantity, "year": year, "value": float(row[k])}
            for k, year in years
            if row[k] is not None
        ]
    return pl.DataFrame(
        out,
        schema={"ISO": pl.String, "scenario": pl.String, "quantity": pl.String, "year": pl.Int64, "value": pl.Float64},
    )


def load_ssp_paths(cache_dir: Path, names: Mapping[str, str]) -> pl.DataFrame:
    """
    Population and GDP-per-capita paths of the countries in ``names``, read from the user's copy of the workbook.

    Parameters
    ----------
    cache_dir : Path
        Folder holding ``ssp_basic_drivers_release_3.2_full.xlsx`` (see :data:`SSP_BASIC_ELEMENTS`).
    names : mapping of str to str
        The database's name of each wanted country, by ISO3 (see :func:`database_names`).

    Returns
    -------
    table : polars.DataFrame
        Columns ISO, scenario, quantity, year, value. Scenarios include the "Historical Reference" and SSP1 to SSP5.

    Raises
    ------
    ValueError
        If a wanted country has no value for some series.
    """
    path = SSP_BASIC_ELEMENTS.require(cache_dir)
    workbook = openpyxl.load_workbook(path, read_only=True)
    try:
        table = parse_rows(workbook["data"].iter_rows(values_only=True), names)
    finally:
        workbook.close()
    found = set(table["ISO"].unique())
    if missing := sorted(set(names) - found):
        raise ValueError(f"no SSP values for {missing}; check the names against the database's region list")
    return table
