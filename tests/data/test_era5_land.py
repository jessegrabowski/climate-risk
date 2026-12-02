import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.era5_land import (
    ERA5_LAND_DATASET,
    era5_land_request,
    load_era5_land_monthly,
    transform_era5_land_months,
)


def year_file(path=None):
    """A year's file as published: SI units along ``valid_time``, longitudes from 0 to 360, the sea missing."""
    shape = (12, 2, 3)
    ones = np.ones(shape, dtype="float32")
    fields = {
        "swvl1": 0.25 * ones,
        "t2m": 300.0 * ones,
        "tp": 0.004 * ones,
        "pev": -0.006 * ones,
    }
    fields["tp"][:, 0, 0] = np.arange(12) * 0.001
    for field in fields.values():
        field[:, 1, 1] = np.nan
    raw = xr.Dataset(
        {name: (("valid_time", "latitude", "longitude"), field) for name, field in fields.items()},
        coords={
            "valid_time": pd.date_range("2005-01-01", periods=12, freq="MS"),
            "latitude": [31.0, 30.9],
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
            year_file(target)

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_asks_for_the_four_variables_for_every_month_of_one_year():
    request = era5_land_request(2005)

    assert request["year"] == ["2005"]
    assert isinstance(request["month"], list) and len(request["month"]) == 12
    assert isinstance(request["variable"], list) and len(request["variable"]) == 4
    assert "area" not in request


def test_a_region_is_sent_in_the_order_the_dataset_takes_it():
    assert era5_land_request(2005, area=(-96, 25, -80, 36))["area"] == [36, -96, 25, -80]


def test_the_fields_are_in_degrees_celsius_and_millimeters_per_day_on_longitudes_from_minus_180_to_180():
    months = transform_era5_land_months(year_file())

    assert list(months.data_vars) == ["soil_moisture", "temperature", "precipitation", "potential_evaporation"]
    assert months["longitude"].to_numpy().tolist() == [-180.0, -90.0, 0.0]
    cell = months.isel(latitude=0, longitude=1)
    assert cell["temperature"].to_numpy() == pytest.approx(26.85)
    assert cell["precipitation"].to_numpy() == pytest.approx(4.0)
    assert cell["soil_moisture"].to_numpy() == pytest.approx(0.25)
    assert months.isel(latitude=0, longitude=2)["precipitation"].to_numpy().tolist() == pytest.approx(list(range(12)))
    assert months["precipitation"].attrs["units"] == "mm day-1"


def test_the_files_bookkeeping_coordinates_are_dropped():
    raw = year_file().assign_coords(expver=("valid_time", ["0001"] * 12), number=0)

    assert set(transform_era5_land_months(raw).coords) == {"time", "latitude", "longitude"}


def test_potential_evaporation_is_positive_for_water_that_would_evaporate():
    months = transform_era5_land_months(year_file())

    assert months["potential_evaporation"].isel(latitude=0, longitude=0).to_numpy() == pytest.approx([6.0] * 12)


def test_the_sea_stays_missing():
    months = transform_era5_land_months(year_file())

    # The cell at 180 degrees is the first column once longitudes run from -180.
    assert months["temperature"].isel(latitude=1, longitude=0).isnull().all()
    assert months["temperature"].isel(latitude=0).notnull().all()


def test_a_file_that_names_its_time_axis_time_is_read_as_well():
    raw = year_file().rename({"valid_time": "time"})

    assert transform_era5_land_months(raw)["temperature"].dims == ("time", "latitude", "longitude")


def test_a_year_is_requested_once_and_read_from_its_file(tmp_path, data_store):
    first = load_era5_land_monthly(2005, tmp_path)
    second = load_era5_land_monthly(2005, tmp_path)

    assert (tmp_path / "era5_land" / "monthly_means_2005.nc").exists()
    xr.testing.assert_identical(first, second)
    assert data_store == [(ERA5_LAND_DATASET, era5_land_request(2005))]


def test_a_region_is_a_file_and_a_request_of_its_own(tmp_path, data_store):
    load_era5_land_monthly(2005, tmp_path)
    load_era5_land_monthly(2005, tmp_path, area=(-96, 25, -80, 36))

    assert (tmp_path / "era5_land" / "monthly_means_2005_-96_25_-80_36.nc").exists()
    assert len(data_store) == 2


@pytest.mark.parametrize("year", [1949, 2026])
def test_a_year_outside_the_record_is_refused_before_any_request(tmp_path, data_store, year):
    with pytest.raises(ValueError, match="1950 to 2025"):
        load_era5_land_monthly(year, tmp_path)

    assert data_store == []
