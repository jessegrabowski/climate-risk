import dataclasses
import io
import zipfile

import pandas as pd
import polars as pl
import pytest

from climate_risk.data import lecz
from climate_risk.data.lecz import FOLDER, LECZ, SHEETS, WORKBOOK, load_lecz, transform_lecz

COLUMNS = [
    "ISO3",
    "CountryName",
    "ContinentName",
    "UNRegion",
    "SmallIsland",
    "LandLock",
    "LECZSOURCE",
    "LECZCODE",
    "LECZDESCRIPTION",
    "URSOURCE",
    "URCODE",
    "URDESCRIPTION",
    "variable",
    "year",
    "JOIN",
    "value",
]


def sheet(variable: str, value: float, year: str = "2015") -> pd.DataFrame:
    """One row of a long-format sheet as the workbook lays it out, the year as text."""
    row = [
        "ABW",
        "Aruba",
        "North America",
        "Caribbean",
        True,
        False,
        "MERIT DEM",
        5,
        "0 to 5 Meters",
        "ELEVATION",
        0,
        "No Urban Concept",
        variable,
        year,
        f"ABWMERIT DEM5ELEVATION0{year}",
        value,
    ]
    return pd.DataFrame([row], columns=COLUMNS)


VARIABLES = {
    "ghspop": "ghspop",
    "gpw411": "gpw411",
    "landscan": "landscan",
    "worldpop": "worldpop",
    "landarea": "gpw411-landareakm",
}


def archive_bytes() -> bytes:
    """The release zip: the workbook under ``lecz_v3/data/`` with one row per sheet, plus a sheet left unread."""
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook) as writer:
        for number, name in enumerate(SHEETS):
            sheet(VARIABLES[name], 1000.0 + number).to_excel(writer, sheet_name=name, index=False)
        sheet("ghsbuilt", 1.0, year="2014").to_excel(writer, sheet_name="ghsbuilt", index=False)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(WORKBOOK, workbook.getvalue())
        archive.writestr("lecz-urban-rural-population-land-area-estimates-v3-readme.txt", "December 2021")
    return buffer.getvalue()


@pytest.fixture
def unpinned(monkeypatch):
    """Accept any archive under the declared name, since a test archive cannot match the release's hash."""
    monkeypatch.setattr(lecz, "LECZ", dataclasses.replace(LECZ, sha256=None))


def test_the_declaration_pins_the_release_and_says_where_to_get_it():
    assert LECZ.sha256 == "53d336b0ea8a4a650c998845d6db28d30533ce357391d4bcacef01533245a6d8"
    assert LECZ.homepage.startswith("https://www.earthdata.nasa.gov/")
    assert "10.7927/d1x1-d702" in LECZ.citation


def test_the_sheets_are_stacked_with_their_names_and_values_and_the_year_as_an_integer():
    sheets = {name: pl.from_pandas(sheet(VARIABLES[name], 1000.0 + number)) for number, name in enumerate(SHEETS)}

    estimates = transform_lecz(sheets)

    assert estimates.columns == COLUMNS
    assert estimates["variable"].to_list() == [VARIABLES[name] for name in SHEETS]
    assert estimates["value"].to_list() == [1000.0, 1001.0, 1002.0, 1003.0, 1004.0]
    assert estimates["year"].to_list() == [2015] * 5


def test_an_absent_archive_names_the_path_and_where_to_get_it(tmp_path):
    with pytest.raises(NotImplementedError) as raised:
        load_lecz(tmp_path)

    message = str(raised.value)
    assert str(tmp_path / FOLDER / LECZ.filename) in message
    assert LECZ.homepage in message


def test_another_release_is_refused(tmp_path):
    (tmp_path / FOLDER).mkdir()
    (tmp_path / FOLDER / LECZ.filename).write_bytes(archive_bytes())

    with pytest.raises(ValueError, match="not the release"):
        load_lecz(tmp_path)


def test_a_placed_archive_is_read_once_and_then_from_the_cache(tmp_path, unpinned):
    (tmp_path / FOLDER).mkdir()
    placed = tmp_path / FOLDER / LECZ.filename
    placed.write_bytes(archive_bytes())

    first = load_lecz(tmp_path)
    placed.write_bytes(b"")
    second = load_lecz(tmp_path)

    assert first["variable"].to_list() == [VARIABLES[name] for name in SHEETS]
    assert "ghsbuilt" not in first["variable"].to_list()
    assert first.equals(second)
