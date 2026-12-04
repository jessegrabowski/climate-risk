import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.glofas import GLOFAS_DATASET, glofas_request, load_glofas_discharge, transform_glofas_discharge


def year_file() -> xr.Dataset:
    """A year's file as published: m3 per second, each day stamped at its end, a cell of sea."""
    days = 6
    flow = np.zeros((days, 2, 3), dtype="float32")
    flow[:, 0, 0] = [1.0, 5.0, 2.0, 9.0, 3.0, 4.0]
    flow[:, 0, 2] = 7.0
    flow[:, 1, 1] = np.nan
    return xr.Dataset(
        {"avg_dis": (("valid_time", "latitude", "longitude"), flow, {"units": "m**3 s**-1"})},
        coords={
            "valid_time": pd.date_range("2005-01-02", periods=days),
            "latitude": [31.025, 30.975],
            "longitude": [-179.975, 0.025, 179.975],
            "surface": 0.0,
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


def test_the_request_is_the_consolidated_discharge_of_version_5_for_every_day_of_one_year():
    request = glofas_request(2005)

    assert request["system_version"] == ["version_5_0"]
    assert request["product_type"] == ["consolidated"]
    assert request["variable"] == ["average_river_discharge_in_the_last_24_hours"]
    assert request["year"] == ["2005"]
    assert request["month"] == [f"{month:02d}" for month in range(1, 13)]
    assert request["day"] == [f"{day:02d}" for day in range(1, 32)]
    assert "area" not in request


def test_the_discharge_keeps_the_published_name_stamps_values_and_units():
    discharge = transform_glofas_discharge(year_file())

    assert discharge.name == "avg_dis"
    assert discharge.dims == ("valid_time", "latitude", "longitude")
    assert discharge["valid_time"].to_numpy()[0].astype("datetime64[D]").astype(str) == "2005-01-02"
    assert discharge.isel(latitude=0, longitude=0).to_numpy().tolist() == [1.0, 5.0, 2.0, 9.0, 3.0, 4.0]
    assert discharge.attrs["units"] == "m**3 s**-1"


def test_a_year_is_requested_once_and_read_from_its_file(tmp_path, data_store):
    first = load_glofas_discharge(2005, tmp_path)
    second = load_glofas_discharge(2005, tmp_path)

    assert (tmp_path / "glofas" / "river_discharge_2005.nc").exists()
    assert first.isel(valid_time=3, latitude=0, longitude=0).item() == 9.0
    xr.testing.assert_identical(first, second)
    assert data_store == [(GLOFAS_DATASET, glofas_request(2005))]


def test_force_reload_requests_the_year_again(tmp_path, data_store):
    load_glofas_discharge(2005, tmp_path)
    load_glofas_discharge(2005, tmp_path, force_reload=True)

    assert data_store == [(GLOFAS_DATASET, glofas_request(2005))] * 2


def test_the_first_year_of_the_record_is_requested(tmp_path, data_store):
    load_glofas_discharge(1979, tmp_path)

    assert data_store == [(GLOFAS_DATASET, glofas_request(1979))]


def test_a_year_before_the_record_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="starts in 1979"):
        load_glofas_discharge(1978, tmp_path)

    assert data_store == []
