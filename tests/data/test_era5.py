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
)


def daily_file(days: int = 8) -> xr.Dataset:
    """A year's file as published: meters of water along ``valid_time``, longitudes from 0 to 360."""
    rain = np.zeros((days, 2, 3), dtype="float32")
    rain[:, 0, 0] = np.arange(days) * 0.001
    rain[:, 1, 2] = 0.002
    return xr.Dataset(
        {"tp": (("valid_time", "latitude", "longitude"), rain, {"units": "m"})},
        coords={
            "valid_time": pd.date_range("2005-01-01", periods=days),
            "latitude": [31.0, 30.75],
            "longitude": [0.0, 180.0, 270.0],
            "number": 0,
        },
    )


@pytest.fixture
def data_store(monkeypatch):
    """Answer every request with a year's file, recording the requests made."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            daily_file().to_netcdf(target, engine="h5netcdf")

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_covers_every_day_of_one_year_as_daily_sums_over_the_utc_day():
    request = era5_precipitation_request(2005)

    assert request["year"] == "2005"
    assert request["month"] == [f"{month:02d}" for month in range(1, 13)]
    assert request["day"] == [f"{day:02d}" for day in range(1, 32)]
    assert (request["variable"], request["data_format"]) == (["total_precipitation"], "netcdf")
    assert (request["daily_statistic"], request["time_zone"]) == ("daily_sum", "utc+00:00")
    assert "area" not in request


def test_the_precipitation_is_as_published_on_longitudes_from_minus_180_to_180():
    precip = transform_era5_precipitation(daily_file())

    assert precip.name == "tp"
    assert precip.dims == ("valid_time", "latitude", "longitude")
    assert precip["longitude"].to_numpy().tolist() == [-180.0, -90.0, 0.0]
    assert precip.isel(latitude=1, longitude=1).to_numpy().tolist() == pytest.approx([0.002] * 8)
    assert precip.isel(latitude=0, longitude=2).to_numpy().tolist() == pytest.approx([day * 0.001 for day in range(8)])
    assert precip.attrs["units"] == "m"


def test_a_longitude_of_180_is_wrapped_to_minus_180():
    raw = daily_file().assign_coords(longitude=[0.0, 90.0, 180.0])

    assert transform_era5_precipitation(raw)["longitude"].to_numpy().tolist() == [-180.0, 0.0, 90.0]


def test_a_year_is_requested_once_and_read_from_its_file(tmp_path, data_store):
    first = load_era5_precipitation(2005, tmp_path)
    second = load_era5_precipitation(2005, tmp_path)

    assert (tmp_path / "era5" / "daily_precipitation_2005.nc").exists()
    assert first.isel(valid_time=7, latitude=0, longitude=2).item() == pytest.approx(0.007)
    xr.testing.assert_identical(first, second)
    assert data_store == [(ERA5_DATASET, era5_precipitation_request(2005))]


def test_force_reload_requests_the_year_again(tmp_path, data_store):
    load_era5_precipitation(2005, tmp_path)
    load_era5_precipitation(2005, tmp_path, force_reload=True)

    assert data_store == [(ERA5_DATASET, era5_precipitation_request(2005))] * 2


def test_the_first_year_of_the_record_is_requested(tmp_path, data_store):
    load_era5_precipitation(1940, tmp_path)

    assert data_store == [(ERA5_DATASET, era5_precipitation_request(1940))]


def test_a_year_before_the_record_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="start in 1940"):
        load_era5_precipitation(1939, tmp_path)

    assert data_store == []
