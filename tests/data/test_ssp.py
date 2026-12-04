from pathlib import Path

import pandas as pd

from climate_risk.data import ssp
from climate_risk.data.ssp import SSP_BASIC_ELEMENTS, load_ssp_paths

POPULATION = ("IIASA-WiC POP 2025", "Population", "million")
INCOME = ("OECD ENV-Growth 2025", "GDP|PPP [per capita]", "USD_2017/yr")


def row(series, scenario, region, values):
    model, variable, unit = series
    return [model, scenario, region, variable, unit, *values]


def write_workbook(cache_dir: Path, rows) -> None:
    """
    Write the sheet as the release lays it out: the five key columns and then the years, with the 2030 column empty for
    the first 100 rows.
    """
    filler = ("IIASA-WiC POP 2025", "Population|Female", "million")
    empty_start = [row(filler, "SSP2", f"Region {number}", [1.0, None]) for number in range(100)]
    sheet = pd.DataFrame(
        empty_start + rows, columns=["Model", "Scenario", "Region", "Variable", "Unit", "2025", "2030"]
    )
    sheet.to_excel(cache_dir / SSP_BASIC_ELEMENTS.filename, sheet_name="data", index=False)


def test_both_series_are_read_for_every_region_with_the_publishers_columns(tmp_path):
    write_workbook(
        tmp_path,
        [row(POPULATION, "SSP2", "World", [8000.0, 8100.0]), row(INCOME, "SSP2", "Laos", [9000.0, 10000.5])],
    )

    paths = load_ssp_paths(tmp_path)

    assert paths.columns == ["Model", "Scenario", "Region", "Variable", "Unit", "year", "value"]
    assert paths.rows() == [
        (INCOME[0], "SSP2", "Laos", INCOME[1], INCOME[2], 2025, 9000.0),
        (INCOME[0], "SSP2", "Laos", INCOME[1], INCOME[2], 2030, 10000.5),
        (POPULATION[0], "SSP2", "World", POPULATION[1], POPULATION[2], 2025, 8000.0),
        (POPULATION[0], "SSP2", "World", POPULATION[1], POPULATION[2], 2030, 8100.0),
    ]


def test_other_rows_of_the_workbook_are_left_out(tmp_path):
    write_workbook(
        tmp_path,
        [
            row(POPULATION, "SSP2", "Laos", [7.0, 8.0]),
            row(("OECD ENV-Growth 2025", "GDP|PPP", "billion USD_2017/yr"), "SSP2", "Laos", [1.0, 2.0]),
            row(("OECD ENV-Growth 2025", "GDP|PPP [per capita]", "USD_2010/yr"), "SSP2", "Laos", [1.0, 2.0]),
        ],
    )

    assert load_ssp_paths(tmp_path)["value"].to_list() == [7.0, 8.0]


def test_a_year_without_a_value_is_dropped_and_each_scenario_keeps_its_own_rows(tmp_path):
    write_workbook(
        tmp_path, [row(POPULATION, "SSP1", "Laos", [7.0, None]), row(POPULATION, "SSP5", "Laos", [7.0, 9.0])]
    )

    paths = load_ssp_paths(tmp_path)

    assert paths.select("Scenario", "year", "value").rows() == [
        ("SSP1", 2025, 7.0),
        ("SSP5", 2025, 7.0),
        ("SSP5", 2030, 9.0),
    ]


def test_a_second_load_reads_the_cache_and_not_the_workbook(tmp_path):
    write_workbook(tmp_path, [row(POPULATION, "SSP2", "Laos", [7.0, 8.0])])
    first = load_ssp_paths(tmp_path)
    write_workbook(tmp_path, [row(POPULATION, "SSP2", "Laos", [1.0, 2.0])])

    assert load_ssp_paths(tmp_path).equals(first)


def test_force_reload_fetches_again_and_rereads_the_workbook(tmp_path, monkeypatch):
    fetched = []

    def fake_fetch(source, cache_dir, *, force=False):
        fetched.append((source, force))
        write_workbook(cache_dir, [row(POPULATION, "SSP2", "Laos", [float(len(fetched)), 8.0])])
        return source.path(cache_dir)

    monkeypatch.setattr(ssp, "fetch", fake_fetch)

    load_ssp_paths(tmp_path)
    reloaded = load_ssp_paths(tmp_path, force_reload=True)

    assert fetched == [(SSP_BASIC_ELEMENTS, False), (SSP_BASIC_ELEMENTS, True)]
    assert reloaded["value"].to_list() == [2.0, 8.0]
