import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.era5 import (
    ERA5_DATASET,
    era5_precipitation_request,
    load_era5_precipitation,
    transform_era5_precipitation,
    wettest_five_days,
)


def daily_file(path=None, days=8):
    """A year's file as published: meters of water along ``valid_time``, longitudes from 0 to 360."""
    rain = np.zeros((days, 2, 3), dtype="float32")
    rain[:, 0, 0] = np.arange(days) * 0.001
    rain[:, 1, 2] = 0.002
    raw = xr.Dataset(
        {"tp": (("valid_time", "latitude", "longitude"), rain)},
        coords={
            "valid_time": pd.date_range("2005-01-01", periods=days),
            "latitude": [31.0, 30.75],
            "longitude": [0.0, 180.0, 270.0],
        },
    )
    if path is not None:
        raw.to_netcdf(path, engine="h5netcdf")

    return raw


@pytest.fixture
def data_store(monkeypatch):
    """Answer every request with a year's file, recording the requests made."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            daily_file(target)

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_covers_every_day_of_one_year_as_daily_sums_over_the_utc_day():
    request = era5_precipitation_request(2005)

    assert request["year"] == "2005"
    assert isinstance(request["month"], list) and len(request["month"]) == 12
    assert isinstance(request["day"], list) and len(request["day"]) == 31
    assert (request["daily_statistic"], request["time_zone"]) == ("daily_sum", "utc+00:00")
    assert "area" not in request


def test_a_region_is_sent_in_the_order_the_dataset_takes_it():
    request = era5_precipitation_request(2005, area=(-96, 25, -80, 36))

    assert request["area"] == [36, -96, 25, -80]


def test_the_totals_are_millimeters_per_day_on_longitudes_from_minus_180_to_180():
    precip = transform_era5_precipitation(daily_file())

    assert precip.dims == ("time", "latitude", "longitude")
    assert precip["longitude"].to_numpy().tolist() == [-180.0, -90.0, 0.0]
    assert precip.isel(latitude=1, longitude=1).to_numpy().tolist() == pytest.approx([2.0] * 8)
    assert precip.isel(latitude=0, longitude=2).to_numpy().tolist() == pytest.approx(list(range(8)))
    assert precip.dtype == "float32"
    assert precip.attrs["units"] == "mm"


def test_a_file_that_names_its_time_axis_time_is_read_as_well():
    raw = daily_file().rename({"valid_time": "time"})

    assert transform_era5_precipitation(raw).dims == ("time", "latitude", "longitude")


def test_the_wettest_run_of_five_days_is_the_largest_total_inside_the_year():
    precip = transform_era5_precipitation(daily_file())

    rx5day = wettest_five_days(precip)

    assert rx5day.dims == ("latitude", "longitude")
    assert rx5day.isel(latitude=0, longitude=2).item() == 3 + 4 + 5 + 6 + 7
    assert rx5day.isel(latitude=1, longitude=1).item() == 10.0


def test_a_cell_with_a_missing_day_has_no_wettest_run():
    raw = daily_file()
    raw["tp"][3, 0, 0] = np.nan

    assert np.isnan(wettest_five_days(transform_era5_precipitation(raw)).isel(latitude=0, longitude=2).item())


def test_a_year_shorter_than_the_window_has_no_wettest_run():
    precip = transform_era5_precipitation(daily_file(days=4))

    with pytest.raises(ValueError, match="shorter than a window"):
        wettest_five_days(precip)


def test_a_year_is_requested_once_and_read_from_its_file(tmp_path, data_store):
    first = load_era5_precipitation(2005, tmp_path)
    second = load_era5_precipitation(2005, tmp_path)

    assert (tmp_path / "era5" / "daily_precipitation_2005.nc").exists()
    xr.testing.assert_identical(first, second)
    assert data_store == [(ERA5_DATASET, era5_precipitation_request(2005))]


def test_a_region_is_a_file_and_a_request_of_its_own(tmp_path, data_store):
    load_era5_precipitation(2005, tmp_path)
    load_era5_precipitation(2005, tmp_path, area=(-96, 25, -80, 36))

    assert (tmp_path / "era5" / "daily_precipitation_2005_-96_25_-80_36.nc").exists()
    assert len(data_store) == 2


@pytest.mark.parametrize("year", [1939, 2026])
def test_a_year_outside_the_record_is_refused_before_any_request(tmp_path, data_store, year):
    with pytest.raises(ValueError, match="1940 to 2025"):
        load_era5_precipitation(year, tmp_path)

    assert data_store == []
