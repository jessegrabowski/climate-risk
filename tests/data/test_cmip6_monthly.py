import zipfile

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from climate_risk.data import copernicus
from climate_risk.data.cmip6_monthly import (
    CMIP6_DATASET,
    cmip6_monthly_request,
    load_monthly,
    monthly_pieces,
    year_ranges,
    yearly_mean,
)

NO_LEAP_YEAR = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def piece(path, first_year, years=1, calendar="noleap", value=0.0):
    """A file as published, with the middle of each month of ``years`` years on a no-leap calendar since 2000."""
    centers = np.concatenate(
        [(first_year - 2000 + year) * 365 + (NO_LEAP_YEAR[:-1] + NO_LEAP_YEAR[1:]) / 2 for year in range(years)]
    )
    field = np.full((len(centers), 2, 3), value, dtype="float32")
    field += np.arange(len(centers), dtype="float32")[:, None, None]
    raw = xr.Dataset(
        {"tas": (("time", "lat", "lon"), field)},
        coords={"time": centers, "lat": [10.0, -10.0], "lon": [0.0, 180.0, 270.0], "height": 2.0},
    )
    raw["time"].attrs = {"units": "days since 2000-01-01", "calendar": calendar}
    raw.to_netcdf(path, engine="h5netcdf")


def archive_of(path, *pieces):
    """An archive as the Data Store returns it, with the pieces and the provenance files it adds."""
    with zipfile.ZipFile(path, "w") as bundle:
        for name, first_year, years in pieces:
            piece(path.with_name(name), first_year, years)
            bundle.write(path.with_name(name), name)
            path.with_name(name).unlink()
        bundle.writestr("provenance.json", "{}")


def test_the_request_names_one_variable_one_model_and_every_month_of_the_years():
    request = cmip6_monthly_request("precipitation", "access_cm2", "ssp2_4_5", [2041, 2040, 2041])

    assert request["variable"] == "precipitation"
    assert request["model"] == "access_cm2"
    assert request["year"] == ["2040", "2041"]
    assert isinstance(request["month"], list) and len(request["month"]) == 12
    assert request["month"][0] == "01"
    assert request["temporal_resolution"] == "monthly"


def test_an_experiment_the_dataset_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="experiment is one of"):
        cmip6_monthly_request("precipitation", "access_cm2", "ssp4_3_4", [2040])


def test_a_set_of_years_is_named_by_its_runs():
    assert year_ranges([2005, 2006, 2007, 2005]) == "2005-2007"
    assert year_ranges([2081, 2041, 2042, 2100]) == "2041-2042_2081_2100"


def test_the_months_come_from_the_models_calendar_and_longitudes_run_from_minus_180_to_180(tmp_path):
    archive_of(tmp_path / "a.zip", ("tas_a.nc", 2005, 2))

    field = monthly_pieces(tmp_path / "a.zip", "tas")

    assert field.dims == ("time", "latitude", "longitude")
    assert field["year"].to_numpy().tolist() == [2005] * 12 + [2006] * 12
    assert field["month"].to_numpy().tolist() == list(range(1, 13)) * 2
    assert field["longitude"].to_numpy().tolist() == [-180.0, -90.0, 0.0]
    assert field["latitude"].to_numpy().tolist() == [-10.0, 10.0]
    assert set(field.coords) == {"time", "latitude", "longitude", "year", "month"}


def test_each_value_stays_with_its_month_and_cell(tmp_path):
    archive_of(tmp_path / "a.zip", ("tas_a.nc", 2005, 1))

    field = monthly_pieces(tmp_path / "a.zip", "tas")

    # The file has the month's number at every cell.
    assert field.sel(latitude=10.0, longitude=0.0).to_numpy().tolist() == list(map(float, range(12)))


def test_pieces_for_stretches_of_years_are_joined_in_time_order(tmp_path):
    archive_of(tmp_path / "a.zip", ("tas_b.nc", 2081, 1), ("tas_a.nc", 2041, 1))

    field = monthly_pieces(tmp_path / "a.zip", "tas")

    assert sorted(set(field["year"].to_numpy().tolist())) == [2041, 2081]
    assert field["year"].to_numpy().tolist() == [2041] * 12 + [2081] * 12


def test_a_month_in_two_pieces_is_refused(tmp_path):
    archive_of(tmp_path / "a.zip", ("tas_a.nc", 2005, 2), ("tas_b.nc", 2006, 1))

    with pytest.raises(ValueError, match="appears in two files"):
        monthly_pieces(tmp_path / "a.zip", "tas")


def test_an_archive_without_a_file_is_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as bundle:
        bundle.writestr("provenance.json", "{}")

    with pytest.raises(ValueError, match="no NetCDF file"):
        monthly_pieces(tmp_path / "a.zip", "tas")


def test_the_yearly_mean_weights_each_month_equally(tmp_path):
    archive_of(tmp_path / "a.zip", ("tas_a.nc", 2005, 2))

    yearly = yearly_mean(monthly_pieces(tmp_path / "a.zip", "tas"))

    assert yearly["year"].to_numpy().tolist() == [2005, 2006]
    assert yearly.isel(latitude=0, longitude=0).to_numpy().tolist() == [5.5, 17.5]


def test_a_year_with_fewer_than_twelve_months_has_no_yearly_mean(tmp_path):
    archive_of(tmp_path / "a.zip", ("tas_a.nc", 2005, 1))
    field = monthly_pieces(tmp_path / "a.zip", "tas").isel(time=slice(0, 11))

    with pytest.raises(ValueError, match="twelve months"):
        yearly_mean(field)


@pytest.fixture
def data_store(monkeypatch):
    """Answer every request with an archive, recording the requests made."""
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def retrieve(self, dataset, request, target):
            requests.append((dataset, request))
            archive_of(Path(target), ("tas_a.nc", int(request["year"][0]), len(request["year"])))

    monkeypatch.setenv("CDSAPI_KEY", "a key")
    monkeypatch.setattr(copernicus.cdsapi, "Client", FakeClient)
    return requests


def test_the_years_are_requested_once_and_read_from_their_archive(tmp_path, data_store):
    first = load_monthly(
        lambda field: field, "near_surface_air_temperature", "tas", "access_cm2", "historical", [2005], tmp_path, False
    )
    second = load_monthly(
        lambda field: field, "near_surface_air_temperature", "tas", "access_cm2", "historical", [2005], tmp_path, False
    )

    assert (tmp_path / "cmip6_monthly" / "near_surface_air_temperature_access_cm2_historical_2005.zip").exists()
    xr.testing.assert_identical(first, second)
    assert data_store == [
        (CMIP6_DATASET, cmip6_monthly_request("near_surface_air_temperature", "access_cm2", "historical", [2005]))
    ]
