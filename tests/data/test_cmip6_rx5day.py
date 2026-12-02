import zipfile

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.cmip6_rx5day import (
    RX5DAY_DATASET,
    cmip6_rx5day_request,
    load_cmip6_rx5day,
    transform_cmip6_rx5day,
)


def model_file(path=None, calendar="noleap"):
    """A model's file as published: three years on the model's calendar, longitudes from 0 to 360, no coordinates
    for the file's own bookkeeping."""
    rain = np.arange(3 * 2 * 3, dtype="float32").reshape(3, 2, 3)
    raw = xr.Dataset(
        {"rx5dayETCCDI": (("time", "lat", "lon"), rain)},
        coords={"time": [182.0, 547.0, 912.5], "lat": [10.0, -10.0], "lon": [0.0, 180.0, 270.0], "height": 2.0},
    )
    raw["time"].attrs = {"units": "days since 2015-1-1", "calendar": calendar}
    if path is not None:
        raw.to_netcdf(path, engine="h5netcdf")

    return raw


def write_archive(target):
    """Put a file inside an archive as the Data Store returns it."""
    inside = target.with_name("rx5dayETCCDI_yr_model.nc")
    model_file(inside)
    with zipfile.ZipFile(target, "w") as bundle:
        bundle.write(inside, inside.name)
    inside.unlink()


@pytest.fixture
def data_store(monkeypatch):
    """Answer every request with a model's archive, recording the requests made."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            write_archive(Path(target))

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_names_one_model_one_member_and_one_experiment():
    request = cmip6_rx5day_request("access_cm2", "ssp2_4_5")

    assert request["model"] == ["access_cm2"]
    assert request["ensemble_member"] == ["r1i1p1f1"]
    assert request["experiment"] == ["ssp2_4_5"]
    assert request["variable"] == ["maximum_5_day_precipitation"]
    assert request["temporal_aggregation"] == ["yearly"]


@pytest.mark.parametrize(("experiment", "period"), [("historical", "1850_2014"), ("ssp5_8_5", "2015_2100")])
def test_the_period_is_the_one_the_dataset_holds_for_the_experiment(experiment, period):
    assert cmip6_rx5day_request("access_cm2", experiment)["period"] == [period]


def test_an_experiment_the_dataset_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="experiment is one of"):
        cmip6_rx5day_request("access_cm2", "ssp4_3_4")


def test_the_years_come_from_the_models_calendar_and_longitudes_run_from_minus_180_to_180():
    rx5day = transform_cmip6_rx5day(model_file())

    assert rx5day.dims == ("year", "latitude", "longitude")
    assert rx5day["year"].to_numpy().tolist() == [2015, 2016, 2017]
    assert rx5day["longitude"].to_numpy().tolist() == [-180.0, -90.0, 0.0]
    assert rx5day["latitude"].to_numpy().tolist() == [-10.0, 10.0]
    assert rx5day.attrs["units"] == "mm"
    assert set(rx5day.coords) == {"year", "latitude", "longitude"}


def test_each_value_stays_with_its_cell():
    rx5day = transform_cmip6_rx5day(model_file())

    # In the file, the first year at 10N is 0, 1, 2 along the longitudes 0, 180 and 270.
    assert rx5day.sel(year=2015, latitude=10.0).to_numpy().tolist() == [1.0, 2.0, 0.0]
    assert rx5day.sel(year=2017, latitude=-10.0, longitude=0.0).item() == 15.0


def test_a_run_is_requested_once_and_read_from_its_archive(tmp_path, data_store):
    first = load_cmip6_rx5day("access_cm2", "historical", tmp_path)
    second = load_cmip6_rx5day("access_cm2", "historical", tmp_path)

    assert (tmp_path / "cmip6_rx5day" / "access_cm2_historical_r1i1p1f1_v2_0.zip").exists()
    xr.testing.assert_identical(first, second)
    assert data_store == [(RX5DAY_DATASET, cmip6_rx5day_request("access_cm2", "historical"))]


def test_each_experiment_is_an_archive_of_its_own(tmp_path, data_store):
    load_cmip6_rx5day("access_cm2", "historical", tmp_path)
    load_cmip6_rx5day("access_cm2", "ssp2_4_5", tmp_path)

    assert len(data_store) == 2
