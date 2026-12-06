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

UNITS = {"swvl1": "m**3 m**-3", "t2m": "K", "tp": "m", "pev": "m"}


def year_file() -> xr.Dataset:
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
    return xr.Dataset(
        {
            name: (("valid_time", "latitude", "longitude"), field, {"units": UNITS[name]})
            for name, field in fields.items()
        },
        coords={
            "valid_time": pd.date_range("2005-01-01", periods=12, freq="MS"),
            "latitude": [31.0, 30.9],
            "longitude": [0.0, 180.0, 270.0],
            "expver": ("valid_time", ["0001"] * 12),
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
            year_file().to_netcdf(target, engine="h5netcdf")

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_asks_for_the_four_variables_for_every_month_of_one_year():
    request = era5_land_request(2005)

    assert request["year"] == ["2005"]
    assert request["month"] == [f"{month:02d}" for month in range(1, 13)]
    assert request["variable"] == [
        "volumetric_soil_water_layer_1",
        "2m_temperature",
        "total_precipitation",
        "potential_evaporation",
    ]
    assert request["data_format"] == "netcdf"
    assert "area" not in request


def test_the_files_names_values_and_units_pass_through_on_longitudes_from_minus_180_to_180():
    months = transform_era5_land_months(year_file())

    assert list(months.data_vars) == ["swvl1", "t2m", "tp", "pev"]
    assert set(months.coords) == {"valid_time", "latitude", "longitude", "expver", "number"}
    assert {name: months[name].attrs["units"] for name in months.data_vars} == UNITS
    assert months["longitude"].to_numpy().tolist() == [-180.0, -90.0, 0.0]
    cell = months.isel(latitude=0, longitude=1)
    assert cell["t2m"].to_numpy() == pytest.approx(300.0)
    assert cell["tp"].to_numpy() == pytest.approx(0.004)
    assert cell["pev"].to_numpy() == pytest.approx(-0.006)
    assert months.isel(latitude=0, longitude=2)["tp"].to_numpy().tolist() == pytest.approx(
        [month * 0.001 for month in range(12)]
    )


def test_a_slice_bounded_on_cell_centers_keeps_the_edge_cells():
    """The published centers carry float noise, and wrapping 263.9 gives -96.10000000000002."""
    raw = year_file().assign_coords(latitude=[31.000000000000004, 30.900000000000002], longitude=[0.0, 180.0, 263.9])

    months = transform_era5_land_months(raw)
    edge = months.sel(latitude=slice(31.0, 30.9), longitude=slice(-96.1, 0.0))

    assert months["latitude"].to_numpy().tolist() == [31.0, 30.9]
    assert months["longitude"].to_numpy().tolist() == [-180.0, -96.1, 0.0]
    assert (edge.sizes["latitude"], edge.sizes["longitude"]) == (2, 2)


def test_the_sea_stays_missing():
    months = transform_era5_land_months(year_file())

    # The cell at 180 degrees is the first column once longitudes run from -180.
    assert months["t2m"].isel(latitude=1, longitude=0).isnull().all()
    assert months["t2m"].isel(latitude=0).notnull().all()


def test_a_year_is_requested_once_and_read_from_its_file(tmp_path, data_store):
    first = load_era5_land_monthly(2005, tmp_path)
    second = load_era5_land_monthly(2005, tmp_path)

    assert (tmp_path / "era5_land" / "monthly_means_2005.nc").exists()
    assert first["tp"].isel(valid_time=7, latitude=0, longitude=2).item() == pytest.approx(0.007)
    xr.testing.assert_identical(first, second)
    assert data_store == [(ERA5_LAND_DATASET, era5_land_request(2005))]


def test_force_reload_requests_the_year_again(tmp_path, data_store):
    load_era5_land_monthly(2005, tmp_path)
    load_era5_land_monthly(2005, tmp_path, force_reload=True)

    assert data_store == [(ERA5_LAND_DATASET, era5_land_request(2005))] * 2


def test_the_first_year_of_the_record_is_requested(tmp_path, data_store):
    load_era5_land_monthly(1950, tmp_path)

    assert data_store == [(ERA5_LAND_DATASET, era5_land_request(1950))]


def test_a_year_before_the_record_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="1950 onward"):
        load_era5_land_monthly(1949, tmp_path)

    assert data_store == []
