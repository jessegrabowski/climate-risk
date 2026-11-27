import polars as pl
import pytest

from climate_risk.data.usgs import transform_comcat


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
    assert events["year"].to_list() == [1999, 2001]
    assert events["magnitude"].to_list() == [6.0, 7.7]


def test_a_repeated_id_is_rejected():
    with pytest.raises(ValueError, match="more than once"):
        transform_comcat(raw(["a", "a"]))
