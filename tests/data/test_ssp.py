import polars as pl
import pytest

from climate_risk.data.ssp import SERIES, SSP_BASIC_ELEMENTS, database_names, load_ssp_paths, transform_ssp_paths

POPULATION = ("IIASA-WiC POP 2025", "Population", "million")
INCOME = ("OECD ENV-Growth 2025", "GDP|PPP [per capita]", "USD_2017/yr")


def sheet(rows):
    """The workbook's sheet: the five key columns and then the years, as the file lays them out."""
    return pl.DataFrame(
        [[*key_columns, *values] for key_columns, values in rows],
        schema=["Model", "Scenario", "Region", "Variable", "Unit", "2020", "2025"],
        orient="row",
    )


def row(series, scenario, region, values):
    model, variable, unit = series
    return (model, scenario, region, variable, unit), values


def test_each_series_lands_under_its_own_name():
    raw = sheet([row(POPULATION, "SSP2", "Laos", [7.0, 8.0]), row(INCOME, "SSP2", "Laos", [9000.0, 10000.0])])

    paths = transform_ssp_paths(raw, {"LAO": "Laos"})

    assert paths.select("quantity", "year", "value").rows() == [
        ("gdp_per_capita", 2020, 9000.0),
        ("gdp_per_capita", 2025, 10000.0),
        ("population", 2020, 7.0),
        ("population", 2025, 8.0),
    ]


def test_the_series_are_the_total_population_and_income_per_head_in_2017_dollars():
    assert SERIES == {POPULATION: "population", INCOME: "gdp_per_capita"}


def test_other_rows_of_the_workbook_are_left_out():
    raw = sheet(
        [
            row(POPULATION, "SSP2", "Laos", [7.0, 8.0]),
            row(("IIASA-WiC POP 2025", "Population|Female", "million"), "SSP2", "Laos", [3.0, 4.0]),
            row(("OECD ENV-Growth 2025", "GDP|PPP", "billion USD_2017/yr"), "SSP2", "Laos", [1.0, 2.0]),
            row(("OECD ENV-Growth 2025", "GDP|PPP [per capita]", "USD_2010/yr"), "SSP2", "Laos", [1.0, 2.0]),
        ]
    )

    paths = transform_ssp_paths(raw, {"LAO": "Laos"})

    assert paths["quantity"].unique().to_list() == ["population"]
    assert paths["value"].to_list() == [7.0, 8.0]


def test_a_country_is_found_by_the_name_the_database_gives_it():
    raw = sheet([row(POPULATION, "SSP1", "Viet Nam", [90.0, 95.0]), row(POPULATION, "SSP1", "Vietnam", [1.0, 2.0])])

    paths = transform_ssp_paths(raw, database_names({"VNM": "Vietnam"}))

    assert paths["ISO"].unique().to_list() == ["VNM"]
    assert paths["value"].to_list() == [90.0, 95.0]


def test_only_the_countries_asked_for_are_named():
    names = database_names({"LAO": "Lao PDR", "THA": "Thailand"})

    assert names == {"LAO": "Laos", "THA": "Thailand"}


def test_regions_that_are_not_wanted_are_skipped():
    raw = sheet([row(POPULATION, "SSP2", "Laos", [7.0, 8.0]), row(POPULATION, "SSP2", "World", [8000.0, 8100.0])])

    assert transform_ssp_paths(raw, {"LAO": "Laos"})["ISO"].unique().to_list() == ["LAO"]


def test_a_year_without_a_value_is_dropped_and_each_scenario_keeps_its_own_rows():
    raw = sheet([row(POPULATION, "SSP1", "Laos", [7.0, None]), row(POPULATION, "SSP5", "Laos", [7.0, 9.0])])

    paths = transform_ssp_paths(raw, {"LAO": "Laos"})

    assert paths.select("scenario", "year", "value").rows() == [
        ("SSP1", 2020, 7.0),
        ("SSP5", 2020, 7.0),
        ("SSP5", 2025, 9.0),
    ]


def test_a_sheet_without_the_key_columns_is_refused():
    raw = sheet([row(POPULATION, "SSP2", "Laos", [7.0, 8.0])]).rename({"Region": "Country"})

    with pytest.raises(ValueError, match="Region"):
        transform_ssp_paths(raw, {"LAO": "Laos"})


def test_a_workbook_that_is_not_there_raises_with_the_license_and_the_path(tmp_path):
    with pytest.raises(NotImplementedError, match="IIASA SSP database terms of use") as raised:
        load_ssp_paths(tmp_path, {"LAO": "Laos"})

    assert str(tmp_path / SSP_BASIC_ELEMENTS.filename) in str(raised.value)


def test_a_workbook_of_another_release_raises_with_the_hash_it_found(tmp_path):
    (tmp_path / SSP_BASIC_ELEMENTS.filename).write_bytes(b"another release")

    with pytest.raises(ValueError, match="not the release this loader is built against"):
        load_ssp_paths(tmp_path, {"LAO": "Laos"})
