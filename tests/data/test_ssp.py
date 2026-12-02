from pathlib import Path

import openpyxl
import pytest

from climate_risk.data.ssp import SERIES, SSP_BASIC_ELEMENTS, database_names, load_ssp_paths, parse_rows

POP = next(key for key, name in SERIES.items() if name == "population")
GDP = next(key for key, name in SERIES.items() if name == "gdp_per_capita")
HEADER = ("Model", "Scenario", "Region", "Variable", "Unit", 2020, 2025, 2030)


def rows():
    return [
        HEADER,
        (POP[0], "SSP2", "Laos", POP[1], POP[2], 7.0, 7.5, None),
        (GDP[0], "SSP2", "Laos", GDP[1], GDP[2], 8000.0, 9000.0, 10000.0),
        (POP[0], "SSP2", "World", POP[1], POP[2], 7800.0, 8000.0, 8200.0),
        ("Another model", "SSP2", "Laos", POP[1], POP[2], 1.0, 1.0, 1.0),
    ]


def test_only_known_series_of_named_countries_are_kept():
    table = parse_rows(rows(), {"LAO": "Laos"})

    assert set(table["ISO"]) == {"LAO"}
    assert set(table["quantity"]) == {"population", "gdp_per_capita"}


def test_empty_cells_are_skipped_and_years_are_numbers():
    table = parse_rows(rows(), {"LAO": "Laos"}).filter(quantity="population").sort("year")

    assert table["year"].to_list() == [2020, 2025]
    assert table["value"].to_list() == [7.0, 7.5]


def test_database_spelling_overrides_the_boundary_name():
    names = database_names({"LAO": "Lao People's Democratic Republic", "NPL": "Nepal"})

    assert names["LAO"] == "Laos"
    assert names["NPL"] == "Nepal"


def write_workbook(directory: Path) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "data"
    for row in rows():
        sheet.append(row)
    workbook.save(SSP_BASIC_ELEMENTS.path(directory))


def test_loading_reads_the_users_workbook(tmp_path: Path):
    write_workbook(tmp_path)

    table = load_ssp_paths(tmp_path, {"LAO": "Laos"})

    assert table.height == 5


def test_a_country_without_values_is_an_error(tmp_path: Path):
    write_workbook(tmp_path)

    with pytest.raises(ValueError, match="NPL"):
        load_ssp_paths(tmp_path, {"LAO": "Laos", "NPL": "Nepal"})


def test_a_missing_workbook_names_the_licence_and_where_to_get_it(tmp_path: Path):
    with pytest.raises(NotImplementedError, match="redistribution"):
        load_ssp_paths(tmp_path, {"LAO": "Laos"})
