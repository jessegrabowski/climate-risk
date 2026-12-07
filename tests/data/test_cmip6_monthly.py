import zipfile

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.cmip6_monthly import (
    CMIP6_DATASET,
    cmip6_monthly_request,
    load_cmip6_monthly,
    transform_cmip6_monthly,
)

NO_LEAP_MONTH_STARTS = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
THIRTY_DAY_MONTH_STARTS = np.arange(13) * 30
TEMPERATURE = ("near_surface_air_temperature", "access_cm2", "historical")
PUBLISHED = {"tas": "K", "pr": "kg m-2 s-1"}


def piece(first_year, years=1, calendar="noleap", level=0.0, short_name="tas") -> xr.Dataset:
    """
    A file as published, with the middle of each month of ``years`` years since 2000 and the run's global attributes,
    of which ``tracking_id`` differs from file to file. Each value is ``level`` plus the month's position in the file,
    100 times the latitude's and 10 times the longitude's.
    """
    starts = THIRTY_DAY_MONTH_STARTS if calendar == "360_day" else NO_LEAP_MONTH_STARTS
    year_length = starts[-1]
    centers = np.concatenate(
        [(first_year - 2000 + year) * year_length + (starts[:-1] + starts[1:]) / 2 for year in range(years)]
    )
    month, lat, lon = np.meshgrid(np.arange(len(centers)), np.arange(2), np.arange(3), indexing="ij")
    field = (level + month + 100 * lat + 10 * lon).astype("float32")
    return xr.Dataset(
        {short_name: (("time", "lat", "lon"), field, {"units": PUBLISHED[short_name]})},
        coords={
            "time": ("time", centers, {"units": "days since 2000-01-01", "calendar": calendar}),
            "lat": [10.0, -10.0],
            "lon": [0.0, 180.0, 270.0],
            "height": 2.0,
        },
        attrs={"variant_label": "r1i1p1f1", "source_id": "ACCESS-CM2", "tracking_id": f"hdl:21.14100/{first_year}"},
    )


def decoded(raw: xr.Dataset) -> xr.Dataset:
    return xr.decode_cf(raw, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))


@pytest.fixture
def data_store(monkeypatch):
    """Answer every request with an archive and the provenance file the store adds, recording the requests made."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            short_name = {"near_surface_air_temperature": "tas", "precipitation": "pr"}[request["variable"]]
            inside = Path(target).with_name(f"{short_name}_Amon_ACCESS-CM2_historical_r1i1p1f1_gn_200501-200512.nc")
            piece(2005, short_name=short_name).to_netcdf(inside, engine="h5netcdf")
            with zipfile.ZipFile(target, "w") as bundle:
                bundle.write(inside, inside.name)
                bundle.writestr("provenance.json", "{}")
            inside.unlink()

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


@pytest.mark.parametrize(("experiment", "first", "last"), [("historical", 1850, 2014), ("ssp2_4_5", 2015, 2100)])
def test_the_request_is_the_whole_run_of_one_variable_from_one_model(experiment, first, last):
    assert cmip6_monthly_request("near_surface_air_temperature", "access_cm2", experiment) == {
        "temporal_resolution": "monthly",
        "experiment": experiment,
        "variable": "near_surface_air_temperature",
        "model": "access_cm2",
        "year": [str(year) for year in range(first, last + 1)],
        "month": [f"{month:02d}" for month in range(1, 13)],
    }


@pytest.mark.parametrize(
    ("variable", "experiment", "message"),
    [
        ("near_surface_air_temperature", "ssp4_3_4", "experiment is one of"),
        ("sea_level", "historical", "variable is one of"),
    ],
)
def test_a_run_the_loader_does_not_read_is_refused(variable, experiment, message):
    with pytest.raises(ValueError, match=message):
        cmip6_monthly_request(variable, "access_cm2", experiment)


def test_the_file_keeps_its_names_units_and_coordinates_with_longitudes_from_minus_180_to_180():
    field = transform_cmip6_monthly([decoded(piece(2005))], "tas")

    assert field.name == "tas"
    assert field.dims == ("time", "lat", "lon")
    assert field.attrs["units"] == "K"
    assert field["height"].item() == 2.0
    assert field["lon"].to_numpy().tolist() == [-180.0, -90.0, 0.0]
    assert field["lat"].to_numpy().tolist() == [-10.0, 10.0]


def test_each_value_stays_with_its_cell():
    field = transform_cmip6_monthly([decoded(piece(2005))], "tas")

    # The file's second latitude is 10S, and its longitudes 0, 180 and 270 sort to 180, 270 and 0.
    assert field.isel(time=0).sel(lat=-10.0).to_numpy().tolist() == [110.0, 120.0, 100.0]


@pytest.mark.parametrize(("calendar", "days_in_february"), [("noleap", 28), ("360_day", 30)])
def test_the_dates_stay_on_the_models_calendar(calendar, days_in_february):
    field = transform_cmip6_monthly([decoded(piece(2005, calendar=calendar))], "tas")

    assert field["time"].dt.month.to_numpy().tolist() == list(range(1, 13))
    assert field["time"].dt.days_in_month.to_numpy()[1] == days_in_february


def test_pieces_for_stretches_of_years_are_joined_in_time_order():
    pieces = [decoded(piece(2081, level=2000.0)), decoded(piece(2041, level=1000.0))]

    field = transform_cmip6_monthly(pieces, "tas")

    assert field["time"].dt.year.to_numpy().tolist() == [2041] * 12 + [2081] * 12
    assert field.sel(lat=10.0, lon=0.0).to_numpy().tolist() == [
        level + month for level in (1000.0, 2000.0) for month in range(12)
    ]


def test_the_runs_attributes_survive_the_join_and_those_that_differ_between_files_are_dropped():
    field = transform_cmip6_monthly([decoded(piece(2041)), decoded(piece(2081))], "tas")

    assert field.attrs["variant_label"] == "r1i1p1f1"
    assert field.attrs["source_id"] == "ACCESS-CM2"
    assert "tracking_id" not in field.attrs


def test_a_month_in_two_pieces_is_refused():
    with pytest.raises(ValueError, match="appears in two files"):
        transform_cmip6_monthly([decoded(piece(2005, years=2)), decoded(piece(2006))], "tas")


def test_a_run_is_requested_once_and_read_from_its_joined_file(tmp_path, data_store):
    first = load_cmip6_monthly(*TEMPERATURE, tmp_path)
    (tmp_path / "cmip6_monthly" / "near_surface_air_temperature_access_cm2_historical.zip").unlink()
    second = load_cmip6_monthly(*TEMPERATURE, tmp_path)

    xr.testing.assert_identical(first, second)
    assert second.attrs["variant_label"] == "r1i1p1f1"
    assert second.isel(time=3).sel(lat=10.0, lon=0.0).item() == 3.0
    assert second["time"].dt.year.to_numpy().tolist() == [2005] * 12
    assert data_store == [(CMIP6_DATASET, cmip6_monthly_request(*TEMPERATURE))]


def test_a_run_the_loader_does_not_read_is_refused_before_any_request(tmp_path, data_store):
    with pytest.raises(ValueError, match="experiment is one of"):
        load_cmip6_monthly("near_surface_air_temperature", "access_cm2", "ssp4_3_4", tmp_path)

    assert data_store == []


def test_precipitation_is_requested_whole_and_keeps_its_published_name_and_units(tmp_path, data_store):
    precipitation = load_cmip6_monthly("precipitation", "access_cm2", "historical", tmp_path)

    assert precipitation.name == "pr"
    assert precipitation.attrs["units"] == "kg m-2 s-1"
    assert precipitation.isel(time=3).sel(lat=-10.0, lon=-90.0).item() == 123.0
    assert data_store == [
        (
            CMIP6_DATASET,
            {
                "temporal_resolution": "monthly",
                "experiment": "historical",
                "variable": "precipitation",
                "model": "access_cm2",
                "year": [str(year) for year in range(1850, 2015)],
                "month": [f"{month:02d}" for month in range(1, 13)],
            },
        )
    ]


def test_force_reload_requests_the_run_again(tmp_path, data_store):
    load_cmip6_monthly(*TEMPERATURE, tmp_path)
    load_cmip6_monthly(*TEMPERATURE, tmp_path, force_reload=True)

    assert data_store == [(CMIP6_DATASET, cmip6_monthly_request(*TEMPERATURE))] * 2


def test_an_archive_without_a_file_is_refused(tmp_path):
    archive = tmp_path / "cmip6_monthly" / "near_surface_air_temperature_access_cm2_historical.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("provenance.json", "{}")

    with pytest.raises(ValueError, match="no NetCDF file"):
        load_cmip6_monthly(*TEMPERATURE, tmp_path)
