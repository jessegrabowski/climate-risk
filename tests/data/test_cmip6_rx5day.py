import zipfile

from pathlib import Path
from typing import Any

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

RUN: dict[str, Any] = {"member": "r1i1p1f1", "period": "1850_2014", "version": "2_0"}


def model_file(offsets=(182.0, 547.0, 912.5), calendar="proleptic_gregorian") -> xr.Dataset:
    """
    A model's file, laid out as ``ncdump -h`` shows
    ``rx5dayETCCDI_yr_ACCESS-CM2_historical_r1i1p1f1_no-base_v20191108_1850-2014_v2-0.nc``: a scalar ``height``
    coordinate, longitudes from 0 to 360, and day offsets on the model's calendar. Cut to three years on a 2 by 3 grid,
    with the latitudes turned over so that sorting them shows.
    """
    rain = np.arange(3 * 2 * 3, dtype="float32").reshape(3, 2, 3)
    return xr.Dataset(
        {"rx5dayETCCDI": (("time", "lat", "lon"), rain, {"units": "mm"})},
        coords={
            "time": ("time", list(offsets), {"units": "days since 2015-1-1", "calendar": calendar}),
            "lat": ("lat", [10.0, -10.0], {"units": "degrees_north"}),
            "lon": ("lon", [0.0, 180.0, 270.0], {"units": "degrees_east"}),
            "height": ((), 2.0, {"units": "m"}),
        },
    )


def decoded(raw: xr.Dataset) -> xr.Dataset:
    return xr.decode_cf(raw, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))


@pytest.fixture
def data_store(monkeypatch):
    """Answer every request with a model's archive, recording each request and where it was stored."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            inside = Path(target).with_name("rx5dayETCCDI_yr_model.nc")
            model_file().to_netcdf(inside, engine="h5netcdf")
            with zipfile.ZipFile(target, "w") as bundle:
                bundle.write(inside, inside.name)
            inside.unlink()

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_request_names_one_model_member_experiment_period_and_version():
    assert cmip6_rx5day_request("fgoals_g3", "historical", member="r2i1p1f1", period="1850_2016", version="1_0") == {
        "variable": ["maximum_5_day_precipitation"],
        "product_type": ["base_independent"],
        "model": ["fgoals_g3"],
        "ensemble_member": ["r2i1p1f1"],
        "experiment": ["historical"],
        "temporal_aggregation": ["yearly"],
        "period": ["1850_2016"],
        "version": ["1_0"],
    }


def test_an_experiment_the_dataset_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="experiment is one of"):
        cmip6_rx5day_request("access_cm2", "ssp4_3_4", **RUN)


def test_the_file_keeps_its_names_units_and_coordinates_on_ascending_axes():
    rx5day = transform_cmip6_rx5day(decoded(model_file()))

    assert rx5day.name == "rx5dayETCCDI"
    assert rx5day.dims == ("time", "lat", "lon")
    assert rx5day["time"].dt.year.to_numpy().tolist() == [2015, 2016, 2017]
    assert rx5day["lon"].to_numpy().tolist() == [-180.0, -90.0, 0.0]
    assert rx5day["lat"].to_numpy().tolist() == [-10.0, 10.0]
    assert rx5day["height"].item() == 2.0
    assert rx5day.attrs["units"] == "mm"
    assert rx5day["lon"].attrs["units"] == "degrees_east"


@pytest.mark.parametrize(
    ("calendar", "years"), [("proleptic_gregorian", [2015, 2016, 2017]), ("360_day", [2016, 2017, 2018])]
)
def test_the_years_follow_the_models_calendar(calendar, years):
    # Day 362 is in December 2015 on the gregorian calendar and past the end of a year of 360 days.
    raw = decoded(model_file(offsets=(362.0, 722.0, 1082.0), calendar=calendar))

    time = transform_cmip6_rx5day(raw)["time"]

    assert time.dt.calendar == calendar
    assert time.dt.year.to_numpy().tolist() == years


def test_each_value_stays_with_its_cell():
    rx5day = transform_cmip6_rx5day(decoded(model_file()))

    # In the file, the first year at 10N is 0, 1, 2 along the longitudes 0, 180 and 270.
    assert rx5day.isel(time=0).sel(lat=10.0).to_numpy().tolist() == [1.0, 2.0, 0.0]
    assert rx5day.isel(time=2).sel(lat=-10.0, lon=0.0).item() == 15.0


def test_a_run_is_requested_once_and_read_from_its_archive(tmp_path, data_store):
    first = load_cmip6_rx5day("access_cm2", "historical", tmp_path, **RUN)
    second = load_cmip6_rx5day("access_cm2", "historical", tmp_path, **RUN)

    assert (tmp_path / "cmip6_rx5day" / "access_cm2_historical_r1i1p1f1_1850_2014_v2_0.zip").exists()
    assert first.isel(time=2).sel(lat=-10.0, lon=0.0).item() == 15.0
    xr.testing.assert_identical(first, second)
    assert data_store == [(RX5DAY_DATASET, cmip6_rx5day_request("access_cm2", "historical", **RUN))]


def test_an_experiment_the_dataset_does_not_hold_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="experiment is one of"):
        load_cmip6_rx5day("access_cm2", "ssp4_3_4", tmp_path, **RUN)

    assert data_store == []


def test_force_reload_requests_the_run_again(tmp_path, data_store):
    load_cmip6_rx5day("access_cm2", "historical", tmp_path, **RUN)
    load_cmip6_rx5day("access_cm2", "historical", tmp_path, force_reload=True, **RUN)

    assert data_store == [(RX5DAY_DATASET, cmip6_rx5day_request("access_cm2", "historical", **RUN))] * 2


@pytest.mark.parametrize(
    ("changed", "name"),
    [
        ({"experiment": "ssp2_4_5"}, "access_cm2_ssp2_4_5_r1i1p1f1_1850_2014_v2_0.zip"),
        ({"member": "r2i1p1f1"}, "access_cm2_historical_r2i1p1f1_1850_2014_v2_0.zip"),
        ({"period": "1850_2016"}, "access_cm2_historical_r1i1p1f1_1850_2016_v2_0.zip"),
        ({"version": "1_0"}, "access_cm2_historical_r1i1p1f1_1850_2014_v1_0.zip"),
    ],
)
def test_each_run_is_a_request_and_an_archive_of_its_own(tmp_path, data_store, changed, name):
    base: dict[str, Any] = {"experiment": "historical", **RUN}
    other = base | changed

    for run in (base, other):
        load_cmip6_rx5day("access_cm2", cache_dir=tmp_path, **run)

    assert data_store == [(RX5DAY_DATASET, cmip6_rx5day_request("access_cm2", **run)) for run in (base, other)]
    assert sorted(path.name for path in (tmp_path / "cmip6_rx5day").iterdir()) == sorted(
        ["access_cm2_historical_r1i1p1f1_1850_2014_v2_0.zip", name]
    )
