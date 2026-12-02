import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.glofas import (
    GLOFAS_DATASET,
    annual_peak,
    glofas_request,
    load_glofas_discharge,
    transform_glofas_discharge,
)


def year_file(path=None, name="avg_dis"):
    """A year's file as published: m3 per second, each day stamped at its end, a cell of sea, longitudes 0 to 360."""
    days = 6
    flow = np.zeros((days, 2, 3), dtype="float32")
    flow[:, 0, 0] = [1.0, 5.0, 2.0, 9.0, 3.0, 4.0]
    flow[:, 0, 2] = 7.0
    flow[:, 1, 1] = np.nan
    raw = xr.Dataset(
        {name: (("valid_time", "latitude", "longitude"), flow)},
        coords={
            "valid_time": pd.date_range("2005-01-02", periods=days),
            "latitude": [31.0, 30.95],
            "longitude": [0.0, 180.0, 270.0],
            "number": 0,
            "surface": 0.0,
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
            requests.append(("client", kwargs))

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            year_file(target)

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_is_the_consolidated_discharge_of_version_5_for_every_day_of_one_year():
    request = glofas_request(2005)

    assert request["system_version"] == ["version_5_0"]
    assert request["product_type"] == ["consolidated"]
    assert request["variable"] == ["average_river_discharge_in_the_last_24_hours"]
    assert request["year"] == ["2005"]
    assert isinstance(request["month"], list) and isinstance(request["day"], list)
    assert (len(request["month"]), len(request["day"])) == (12, 31)
    assert "area" not in request


def test_a_region_is_sent_in_the_order_the_dataset_takes_it():
    assert glofas_request(2005, area=(-96, 25, -80, 36))["area"] == [36, -96, 25, -80]


def test_the_discharge_is_in_m3_per_second_on_longitudes_from_minus_180_to_180():
    discharge = transform_glofas_discharge(year_file())

    assert discharge.dims == ("time", "latitude", "longitude")
    assert discharge["longitude"].to_numpy().tolist() == [-180.0, -90.0, 0.0]
    assert discharge.isel(latitude=0, longitude=2).to_numpy().tolist() == [1.0, 5.0, 2.0, 9.0, 3.0, 4.0]
    assert discharge.isel(latitude=0, longitude=1).to_numpy().tolist() == [7.0] * 6
    assert discharge.attrs["units"] == "m3 s-1"
    assert set(discharge.coords) == {"time", "latitude", "longitude"}
    assert discharge.dtype == "float32"


def test_each_value_is_dated_by_the_day_it_averages_not_the_end_of_it():
    discharge = transform_glofas_discharge(year_file())

    assert discharge["time"].to_numpy()[[0, -1]].astype("datetime64[D]").astype(str).tolist() == [
        "2005-01-01",
        "2005-01-06",
    ]


def test_a_file_that_names_its_variable_dis24_is_read_as_well():
    assert transform_glofas_discharge(year_file(name="dis24")).name == "discharge"


def test_a_file_without_a_discharge_is_refused():
    raw = year_file().rename({"avg_dis": "swvl1"})

    with pytest.raises(ValueError, match="not a discharge"):
        transform_glofas_discharge(raw)


def test_the_peak_is_the_largest_day_and_a_cell_of_sea_has_none():
    peak = annual_peak(transform_glofas_discharge(year_file()))

    assert peak.dims == ("latitude", "longitude")
    assert peak.isel(latitude=0, longitude=2).item() == 9.0
    assert peak.isel(latitude=0, longitude=1).item() == 7.0
    assert np.isnan(peak.isel(latitude=1, longitude=0).item())


def test_a_year_is_requested_once_from_the_flood_store_and_read_from_its_file(tmp_path, data_store):
    first = load_glofas_discharge(2005, tmp_path)
    second = load_glofas_discharge(2005, tmp_path)

    assert (tmp_path / "glofas" / "river_discharge_2005.nc").exists()
    xr.testing.assert_identical(first, second)
    assert data_store == [
        ("client", {"url": "https://ewds.climate.copernicus.eu/api", "quiet": True}),
        (GLOFAS_DATASET, glofas_request(2005)),
    ]


def test_a_region_is_a_file_and_a_request_of_its_own(tmp_path, data_store):
    load_glofas_discharge(2005, tmp_path)
    load_glofas_discharge(2005, tmp_path, area=(-96, 25, -80, 36))

    assert (tmp_path / "glofas" / "river_discharge_2005_-96_25_-80_36.nc").exists()
    assert len([call for call in data_store if call[0] == GLOFAS_DATASET]) == 2


@pytest.mark.parametrize("year", [1978, 2026])
def test_a_year_outside_the_record_is_refused_before_any_request(tmp_path, data_store, year):
    with pytest.raises(ValueError, match="1979 to 2025"):
        load_glofas_discharge(year, tmp_path)

    assert data_store == []
