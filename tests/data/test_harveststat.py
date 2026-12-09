import io

import polars as pl

from climate_risk.data.harveststat import HARVESTSTAT, load_harveststat, transform_harveststat

HEADER = (
    "fnid,country,country_code,admin_1,admin_2,product,season_name,planting_year,planting_month,harvest_year,"
    "harvest_month,crop_production_system,qc_flag,area,production,yield"
)

ROWS = [
    "ZM2011A101,Zambia,ZM,Central,none,Maize,Main,2018,11,2019,6,All (PS),0,231560.0,630441.0,2.7225470720331663",
    "ZM2011A101,Zambia,ZM,Central,none,Maize,Main,2019,11,2020,6,All (PS),1,,712005.0,",
]


def data_file(rows=ROWS) -> bytes:
    """The release's CSV: unquoted fields, ``none`` for a missing second level, an empty field where nothing was
    reported."""
    return ("\n".join([HEADER, *rows]) + "\n").encode()


def test_the_columns_keep_their_names_and_values_and_are_typed():
    records = transform_harveststat(pl.read_csv(io.BytesIO(data_file()), infer_schema=False))

    assert records.columns == HEADER.split(",")
    assert records["production"].to_list() == [630441.0, 712005.0]
    assert records["harvest_year"].to_list() == [2019, 2020]
    assert records["qc_flag"].to_list() == [0, 1]
    assert records["admin_2"].to_list() == ["none", "none"]


def test_an_unreported_area_and_yield_are_null_not_zero():
    records = transform_harveststat(pl.read_csv(io.BytesIO(data_file()), infer_schema=False))

    assert records["area"].to_list() == [231560.0, None]
    assert records["yield"].to_list() == [2.7225470720331663, None]


def test_the_file_is_downloaded_once_and_then_read_from_the_cache(tmp_path, serve_downloads):
    requested = serve_downloads({HARVESTSTAT.url: data_file()})

    first = load_harveststat(tmp_path)
    second = load_harveststat(tmp_path)

    assert HARVESTSTAT.path(tmp_path).exists()
    assert requested == [HARVESTSTAT.url]
    assert first["production"].to_list() == [630441.0, 712005.0]
    assert first.equals(second)


def test_force_reload_downloads_the_file_again(tmp_path, serve_downloads):
    requested = serve_downloads({HARVESTSTAT.url: data_file()})

    load_harveststat(tmp_path)
    load_harveststat(tmp_path, force_reload=True)

    assert requested == [HARVESTSTAT.url, HARVESTSTAT.url]
