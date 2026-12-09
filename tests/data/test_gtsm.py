import zipfile

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.gtsm import GTSM_DATASET, SHORT_NAMES, gtsm_request, load_gtsm, transform_gtsm_months


def gtsm_month(month: int, level: float, stations=(0, 1, 2), short_name: str = "surge") -> xr.Dataset:
    """Two days of one month's file of ``short_name``, every station at ``level`` meters, as the v3 files lay it out."""
    return xr.Dataset(
        {short_name: (("time", "stations"), np.full((2, len(stations)), level))},
        coords={
            "time": pd.date_range(f"2005-{month:02d}-01", periods=2),
            "stations": list(stations),
            "station_x_coordinate": ("stations", [10.0 + station for station in stations]),
            "station_y_coordinate": ("stations", [-5.0 - station for station in stations]),
        },
    )


@pytest.fixture
def data_store(tmp_path, monkeypatch):
    """Answer a request with a zip of the months February then January, named as the v3 archives name them."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            short_name = SHORT_NAMES[request["variable"][0]]
            with zipfile.ZipFile(target, "w") as archive:
                for month, level in ((2, 0.2), (1, 0.1)):
                    member = tmp_path / f"reanalysis_{short_name}_dailymax_2005_{month:02d}_v3.nc"
                    gtsm_month(month, level, short_name=short_name).to_netcdf(member, engine="h5netcdf")
                    archive.write(member, member.name)

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_covers_every_month_of_one_reanalysis_year():
    request = gtsm_request("storm_surge_residual", 2005)

    assert request["variable"] == ["storm_surge_residual"]
    assert request["year"] == ["2005"]
    assert request["month"] == [f"{month:02d}" for month in range(1, 13)]
    assert (request["experiment"], request["temporal_aggregation"]) == ("reanalysis", "daily_maximum")


def test_the_months_are_joined_in_time_order_with_the_station_positions():
    surge = transform_gtsm_months([gtsm_month(2, 0.2), gtsm_month(1, 0.1)], short_name="surge")

    assert surge.sizes == {"time": 4, "stations": 3}
    assert surge.isel(stations=0).to_numpy().tolist() == [0.1, 0.1, 0.2, 0.2]
    assert surge["station_x_coordinate"].to_numpy().tolist() == [10.0, 11.0, 12.0]


def test_months_covering_different_stations_are_refused():
    """The stations are an index into the year, so a month that lists others would misalign every series."""
    with pytest.raises(ValueError):
        transform_gtsm_months([gtsm_month(1, 0.1), gtsm_month(2, 0.2, stations=(0, 1, 3))], short_name="surge")


def test_a_year_is_requested_once_and_read_from_its_archive(tmp_path, data_store):
    first = load_gtsm("storm_surge_residual", 2005, tmp_path)
    second = load_gtsm("storm_surge_residual", 2005, tmp_path)

    assert (tmp_path / "gtsm" / "surge_daily_maximum_2005.zip").exists()
    assert first.isel(stations=0).to_numpy().tolist() == [0.1, 0.1, 0.2, 0.2]
    xr.testing.assert_identical(first, second)
    assert data_store == [(GTSM_DATASET, gtsm_request("storm_surge_residual", 2005))]


def test_a_year_outside_the_reanalysis_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="1950 to 2024"):
        load_gtsm("storm_surge_residual", 2025, tmp_path)
    with pytest.raises(ValueError, match="1950 to 2024"):
        load_gtsm("storm_surge_residual", 1949, tmp_path)

    assert data_store == []


def test_the_total_water_level_is_read_from_its_own_archive(tmp_path, data_store):
    """The v3 total water level files call the variable ``waterlevel``, not the form's ``total_water_level``."""
    load_gtsm("storm_surge_residual", 2005, tmp_path)
    level = load_gtsm("total_water_level", 2005, tmp_path)

    assert level.name == "waterlevel"
    assert level.isel(stations=0).to_numpy().tolist() == [0.1, 0.1, 0.2, 0.2]
    assert (tmp_path / "gtsm" / "waterlevel_daily_maximum_2005.zip").exists()
    assert [request["variable"] for _, request in data_store] == [["storm_surge_residual"], ["total_water_level"]]


def test_an_unknown_variable_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="storm_surge_residual, total_water_level"):
        load_gtsm("mean_sea_level", 2005, tmp_path)

    assert data_store == []
