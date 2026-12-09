import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.era5_monthly import (
    ERA5_MONTHLY_DATASET,
    SHORT_NAMES,
    era5_monthly_request,
    load_era5_monthly,
    transform_era5_monthly,
)

UNITS = {"tp": "m", "t2m": "K"}


def year_file(short_name: str = "tp") -> xr.Dataset:
    """
    A year's file as published: one variable in SI units along ``valid_time``, latitude from north to south and
    longitude from 0 to 360. Precipitation is stamped at 06:00 on the first of the month and temperature at 00:00.
    """
    values = np.ones((12, 2, 3), dtype="float32") * (0.004 if short_name == "tp" else 300.0)
    values[:, 0, 0] = np.arange(12, dtype="float32")
    hours = 6 if short_name == "tp" else 0
    return xr.Dataset(
        {short_name: (("valid_time", "latitude", "longitude"), values, {"units": UNITS[short_name]})},
        coords={
            "valid_time": pd.date_range("2024-01-01", periods=12, freq="MS") + pd.Timedelta(hours=hours),
            "latitude": [90.0, 89.75],
            "longitude": [0.0, 180.0, 359.75],
            "expver": ("valid_time", ["0001"] * 12),
            "number": 0,
        },
    )


@pytest.fixture
def data_store(monkeypatch):
    """Answer every request with a year's file of the variable asked for, recording the requests made."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            year_file(SHORT_NAMES[request["variable"][0]]).to_netcdf(target, engine="h5netcdf")

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_asks_for_one_variable_for_every_month_of_one_year_of_the_globe():
    request = era5_monthly_request("2m_temperature", 2024)

    assert request["variable"] == ["2m_temperature"]
    assert request["year"] == ["2024"]
    assert request["month"] == [f"{month:02d}" for month in range(1, 13)]
    assert request["product_type"] == ["monthly_averaged_reanalysis"]
    assert "area" not in request


def test_the_values_names_and_units_pass_through_on_longitudes_from_minus_180_to_180():
    months = transform_era5_monthly(year_file("tp"), short_name="tp")

    assert months.name == "tp"
    assert months.attrs["units"] == "m"
    assert months["longitude"].to_numpy().tolist() == [-180.0, -0.25, 0.0]
    assert months["latitude"].to_numpy().tolist() == [90.0, 89.75]
    assert months.isel(latitude=0).sel(longitude=0.0).to_numpy().tolist() == pytest.approx(list(range(12)))
    assert months.isel(latitude=1).sel(longitude=-180.0).to_numpy() == pytest.approx(np.full(12, 0.004))


def test_precipitation_keeps_its_six_oclock_stamp():
    """The published monthly tp is stamped 06:00 on the first of the month, t2m 00:00."""
    precip = transform_era5_monthly(year_file("tp"), short_name="tp")
    temperature = transform_era5_monthly(year_file("t2m"), short_name="t2m")

    assert precip["valid_time"].dt.hour.to_numpy().tolist() == [6] * 12
    assert temperature["valid_time"].dt.hour.to_numpy().tolist() == [0] * 12


def test_a_variable_and_year_is_requested_once_and_read_from_its_file(tmp_path, data_store):
    first = load_era5_monthly("2m_temperature", 2024, tmp_path)
    second = load_era5_monthly("2m_temperature", 2024, tmp_path)

    assert (tmp_path / "era5_monthly" / "t2m_2024.nc").exists()
    assert first.name == "t2m"
    assert first.isel(valid_time=7, latitude=0).sel(longitude=0.0).item() == pytest.approx(7.0)
    xr.testing.assert_identical(first, second)
    assert data_store == [(ERA5_MONTHLY_DATASET, era5_monthly_request("2m_temperature", 2024))]


def test_each_variable_has_its_own_file(tmp_path, data_store):
    load_era5_monthly("total_precipitation", 2024, tmp_path)
    load_era5_monthly("2m_temperature", 2024, tmp_path)

    assert sorted(path.name for path in (tmp_path / "era5_monthly").iterdir()) == ["t2m_2024.nc", "tp_2024.nc"]
    assert len(data_store) == 2


def test_force_reload_requests_the_year_again(tmp_path, data_store):
    load_era5_monthly("total_precipitation", 2024, tmp_path)
    load_era5_monthly("total_precipitation", 2024, tmp_path, force_reload=True)

    assert data_store == [(ERA5_MONTHLY_DATASET, era5_monthly_request("total_precipitation", 2024))] * 2


def test_the_first_year_of_the_record_is_requested(tmp_path, data_store):
    load_era5_monthly("total_precipitation", 1940, tmp_path)

    assert data_store == [(ERA5_MONTHLY_DATASET, era5_monthly_request("total_precipitation", 1940))]


def test_a_year_before_the_record_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="1940 onward"):
        load_era5_monthly("total_precipitation", 1939, tmp_path)

    assert data_store == []


def test_an_unknown_variable_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="total_precipitation, 2m_temperature"):
        load_era5_monthly("volumetric_soil_water_layer_1", 2024, tmp_path)

    assert data_store == []
