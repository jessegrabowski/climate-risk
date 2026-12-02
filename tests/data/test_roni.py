from datetime import date

import polars as pl
import pytest

from polars.testing import assert_frame_equal

from climate_risk.data.roni import RONI, annual_roni, load_roni_data, transform_roni

SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]

# The layout CPC serves: a header row, then one right-aligned row per season. 1950 is complete,
# 1951 stops after two seasons as the live file does in its last year.
PUBLISHED = "SEAS   YR  ANOM\n" + "".join(
    f"{season}  {year} {anomaly:5.2f}\n"
    for year, anomalies in ((1950, [-1.0] * 11 + [-2.0]), (1951, [0.5, 0.7]))
    for season, anomaly in zip(SEASONS, anomalies, strict=False)
)


def seasonal(year, anomalies):
    return pl.DataFrame({"Date": [date(year, month, 1) for month in range(1, len(anomalies) + 1)], "roni": anomalies})


def test_each_season_is_dated_to_its_center_month_in_the_labeled_year():
    """NDJ 1950 is centered on December 1950, so it must not drift into January of either year."""
    raw = pl.DataFrame(
        {"SEAS": ["DJF", "JAS", "NDJ"], "YR": ["1950", "1950", "1950"], "ANOM": ["-1.19", "0.4", "-0.8"]}
    )

    frame = transform_roni(raw)

    assert frame.columns == ["Date", "roni"]
    assert frame["Date"].to_list() == [date(1950, 1, 1), date(1950, 8, 1), date(1950, 12, 1)]
    assert frame["roni"].to_list() == [-1.19, 0.4, -0.8]


def test_an_unknown_season_label_is_refused():
    """A renamed season would otherwise become a null date and drop out of every annual mean."""
    raw = pl.DataFrame({"SEAS": ["XYZ"], "YR": ["1950"], "ANOM": ["0.1"]})

    with pytest.raises(pl.exceptions.InvalidOperationError):
        transform_roni(raw)


def test_the_peak_is_the_season_furthest_from_zero_with_its_sign():
    annual = annual_roni(seasonal(1990, [0.5] * 10 + [-1.5, 1.0]))

    assert annual["roni_peak"].to_list() == [-1.5]
    assert annual["roni_annual_mean"].to_list() == [pytest.approx((0.5 * 10 - 1.5 + 1.0) / 12)]


def test_a_year_missing_a_season_is_dropped():
    annual = annual_roni(pl.concat([seasonal(1990, [0.0] * 12), seasonal(1991, [1.0] * 11)]))

    assert annual["Date"].to_list() == [date(1990, 1, 1)]


def test_the_published_table_loads_season_by_season(tmp_path, serve_downloads):
    serve_downloads({RONI.url: PUBLISHED.encode()})

    frame = load_roni_data(tmp_path)

    assert len(frame) == 14
    assert frame["Date"][-1] == date(1951, 2, 1)
    assert frame.filter(pl.col("Date") == date(1950, 12, 1))["roni"].to_list() == [pytest.approx(-2.0)]


def test_a_warm_cache_survives_the_raw_download_being_deleted(tmp_path, serve_downloads):
    requested = serve_downloads({RONI.url: PUBLISHED.encode()})
    first = load_roni_data(tmp_path)
    RONI.path(tmp_path).unlink()

    assert_frame_equal(load_roni_data(tmp_path), first)
    assert requested == [RONI.url]


def test_force_reload_downloads_the_revised_file(tmp_path, serve_downloads):
    """CPC revises recent seasons, and refreshing is the only way to pick the revision up."""
    serve_downloads({RONI.url: PUBLISHED.encode()})
    load_roni_data(tmp_path)

    requested = serve_downloads({RONI.url: PUBLISHED.replace("0.70", "0.90").encode()})

    assert load_roni_data(tmp_path, force_reload=True)["roni"][-1] == pytest.approx(0.9)
    assert requested == [RONI.url, RONI.url]
