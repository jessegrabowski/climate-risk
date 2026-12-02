import zipfile

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.gtsm import GTSM_DATASET, gtsm_surge_request, load_gtsm_surge, transform_surge_months


def surge_month(month: int, level: float, stations=(0, 1, 2)) -> xr.Dataset:
    """Two days of one month's file, every station at ``level`` meters."""
    return xr.Dataset(
        {"surge": (("time", "stations"), np.full((2, len(stations)), level))},
        coords={
            "time": pd.date_range(f"2005-{month:02d}-01", periods=2),
            "stations": list(stations),
            "station_x_coordinate": ("stations", [10.0 + station for station in stations]),
            "station_y_coordinate": ("stations", [-5.0 - station for station in stations]),
        },
    )


@pytest.fixture
def data_store(tmp_path, monkeypatch):
    """Answer a surge request with a zip of the months February then January, recording each request."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            with zipfile.ZipFile(target, "w") as archive:
                for month, level in ((2, 0.2), (1, 0.1)):
                    member = tmp_path / f"reanalysis_surge_dailymax_2005_{month:02d}_v3.nc"
                    surge_month(month, level).to_netcdf(member, engine="h5netcdf")
                    archive.write(member, member.name)

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_covers_every_month_of_one_reanalysis_year():
    request = gtsm_surge_request(2005)

    assert request["year"] == ["2005"]
    assert request["month"] == [f"{month:02d}" for month in range(1, 13)]
    assert (request["experiment"], request["temporal_aggregation"]) == ("reanalysis", "daily_maximum")


def test_the_months_are_joined_in_time_order_with_the_station_positions():
    surge = transform_surge_months([surge_month(2, 0.2), surge_month(1, 0.1)])

    assert surge.sizes == {"time": 4, "stations": 3}
    assert surge.isel(stations=0).to_numpy().tolist() == [0.1, 0.1, 0.2, 0.2]
    assert surge["station_x_coordinate"].to_numpy().tolist() == [10.0, 11.0, 12.0]


def test_months_covering_different_stations_are_refused():
    """The stations are an index into the year, so a month that lists others would misalign every series."""
    with pytest.raises(ValueError):
        transform_surge_months([surge_month(1, 0.1), surge_month(2, 0.2, stations=(0, 1, 3))])


def test_a_year_is_requested_once_and_read_from_its_archive(tmp_path, data_store):
    first = load_gtsm_surge(2005, tmp_path)
    second = load_gtsm_surge(2005, tmp_path)

    assert (tmp_path / "gtsm" / "surge_daily_maximum_2005.zip").exists()
    assert first.isel(stations=0).to_numpy().tolist() == [0.1, 0.1, 0.2, 0.2]
    xr.testing.assert_identical(first, second)
    assert data_store == [(GTSM_DATASET, gtsm_surge_request(2005))]


def test_a_year_outside_the_reanalysis_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="1950 to 2024"):
        load_gtsm_surge(2025, tmp_path)

    assert data_store == []
