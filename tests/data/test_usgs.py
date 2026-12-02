from datetime import date

import polars as pl
import pytest

from polars.testing import assert_frame_equal

from climate_risk.data.usgs import COMCAT_LARGE_SHALLOW, load_comcat_earthquakes, transform_comcat

# Some of the columns the service returns, in its order, including ones the transform drops.
PUBLISHED = (
    "time,latitude,longitude,depth,mag,magType,nst,gap,dmin,rms,net,id,updated,place,type\n"
    "2001-01-26T03:16:40.500Z,23.4,70.2,16,7.7,mw,,,,1.2,us,usp000a4j2,2022-04-30T03:12:30.000Z,"
    '"Gujarat, India",earthquake\n'
    "1999-12-31T23:59:59.000Z,-1.0,100.0,33,6,mw,,,,0.9,us,usp0009m4a,2016-11-09T21:32:12.000Z,"
    '"southern Sumatra, Indonesia",earthquake\n'
)


def raw(ids: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": ids,
            "time": ["2001-01-26T03:16:40.500Z", "1999-12-31T23:59:59.000Z"],
            "latitude": [23.4, -1.0],
            "longitude": [70.2, 100.0],
            "depth": [16.0, 33],
            "mag": [7.7, 6],
            "magType": ["mw", "mw"],
        }
    )


def test_events_are_sorted_and_dated_in_utc():
    events = transform_comcat(raw(["b", "a"]))

    assert events["id"].to_list() == ["a", "b"]
    assert events["date"].to_list() == [date(1999, 12, 31), date(2001, 1, 26)]
    assert events["year"].to_list() == [1999, 2001]
    assert events["magnitude"].to_list() == [6.0, 7.7]


def test_a_repeated_id_is_rejected():
    with pytest.raises(ValueError, match="more than once"):
        transform_comcat(raw(["a", "a"]))


def test_the_published_csv_loads_with_only_the_kept_columns(tmp_path, serve_downloads):
    serve_downloads({COMCAT_LARGE_SHALLOW.url: PUBLISHED.encode()})

    events = load_comcat_earthquakes(tmp_path)

    assert events.columns == [
        "id",
        "time",
        "date",
        "year",
        "latitude",
        "longitude",
        "depth_km",
        "magnitude",
        "magnitude_type",
    ]
    assert events["id"].to_list() == ["usp0009m4a", "usp000a4j2"]
    assert events["depth_km"].to_list() == [33.0, 16.0]


def test_a_column_the_transform_ignores_cannot_fail_the_read(tmp_path, serve_downloads):
    """polars infers each column's type from the first 100 rows, so an unused column holding integers there and a
    fraction further down would otherwise stop the whole load."""
    header = PUBLISHED.split("\n", 1)[0]
    station_counts = ["12"] * 149 + ["12.5"]
    rows = [
        f"2001-01-26T03:16:40.500Z,23.4,70.2,16,7.7,mw,{stations},,,1.2,us,event{index},2022-04-30T03:12:30.000Z,"
        f'"Gujarat, India",earthquake'
        for index, stations in enumerate(station_counts)
    ]
    serve_downloads({COMCAT_LARGE_SHALLOW.url: "\n".join([header, *rows, ""]).encode()})

    assert load_comcat_earthquakes(tmp_path).height == 150


def test_a_warm_cache_survives_the_raw_download_being_deleted(tmp_path, serve_downloads):
    requested = serve_downloads({COMCAT_LARGE_SHALLOW.url: PUBLISHED.encode()})
    first = load_comcat_earthquakes(tmp_path)
    COMCAT_LARGE_SHALLOW.path(tmp_path).unlink()

    assert_frame_equal(load_comcat_earthquakes(tmp_path), first)
    assert requested == [COMCAT_LARGE_SHALLOW.url]


def test_force_reload_downloads_the_revised_catalog(tmp_path, serve_downloads):
    """USGS revises magnitudes after the fact, and refreshing is the only way to pick the revision up."""
    serve_downloads({COMCAT_LARGE_SHALLOW.url: PUBLISHED.encode()})
    load_comcat_earthquakes(tmp_path)

    requested = serve_downloads({COMCAT_LARGE_SHALLOW.url: PUBLISHED.replace(",7.7,", ",7.6,").encode()})

    assert load_comcat_earthquakes(tmp_path, force_reload=True)["magnitude"].to_list() == [6.0, 7.6]
    assert requested == [COMCAT_LARGE_SHALLOW.url, COMCAT_LARGE_SHALLOW.url]
