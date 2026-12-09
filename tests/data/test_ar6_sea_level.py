import io
import zipfile

import numpy as np
import pytest
import xarray as xr

from climate_risk.data.ar6_sea_level import (
    AR6_SEA_LEVEL,
    FOLDER,
    load_ar6_sea_level,
    projection_member,
    transform_ar6_sea_level,
)

MEMBER = (
    "ar6-regional-confidence/regional/confidence_output_files/medium_confidence/ssp245/"
    "total_ssp245_medium_confidence_values.nc"
)


def projection_file() -> xr.Dataset:
    """
    A projection file as published: millimeters in int16 behind a fill value of -32768 along quantiles, years and
    locations, with the positions as data variables along locations.
    """
    values = np.array([[[100, 200, -32768], [300, 400, 500]]] * 3, dtype="int16")
    raw = xr.Dataset(
        {
            "sea_level_change": (("quantiles", "years", "locations"), values, {"units": "mm"}),
            "lat": ("locations", np.array([17.9, 10.5, -6.1], dtype="float32")),
            "lon": ("locations", np.array([102.6, 106.7, 106.8], dtype="float32")),
        },
        coords={
            "quantiles": [0.05, 0.5, 0.95],
            "years": np.array([2020, 2100], dtype="int32"),
            "locations": np.array([1, 2, 1000000001], dtype="int32"),
        },
    )
    raw["sea_level_change"].encoding["_FillValue"] = -32768
    return raw


def archive_bytes() -> bytes:
    """The release zip holding one projection file at its published path."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(MEMBER, projection_file().to_netcdf(engine="h5netcdf"))
    return buffer.getvalue()


def test_a_projection_is_named_by_confidence_scenario_and_component():
    assert projection_member("medium", "ssp245", "total") == MEMBER
    assert projection_member("low", "ssp585", "AIS").endswith(
        "low_confidence/ssp585/AIS_ssp585_low_confidence_values.nc"
    )


def test_a_projection_that_is_not_published_is_refused():
    with pytest.raises(ValueError, match="ssp126, ssp245, ssp585"):
        projection_member("low", "ssp119", "total")
    with pytest.raises(ValueError, match="medium, low"):
        projection_member("high", "ssp245", "total")
    with pytest.raises(ValueError, match="total, AIS"):
        projection_member("medium", "ssp245", "thermal")


def test_the_change_keeps_its_values_and_units_and_carries_the_positions():
    raw = xr.open_dataset(io.BytesIO(projection_file().to_netcdf(engine="h5netcdf")), engine="h5netcdf")

    change = transform_ar6_sea_level(raw)

    assert change.dims == ("quantiles", "years", "locations")
    assert change.attrs["units"] == "mm"
    assert change.sel(quantiles=0.5, years=2100).to_numpy().tolist() == [300.0, 400.0, 500.0]
    assert np.isnan(change.sel(quantiles=0.5, years=2020, locations=1000000001).item())
    assert change["lat"].to_numpy().tolist() == pytest.approx([17.9, 10.5, -6.1])


def test_the_archive_is_downloaded_once_and_the_file_unpacked_once(tmp_path, serve_downloads):
    requested = serve_downloads({AR6_SEA_LEVEL.url: archive_bytes()})

    first = load_ar6_sea_level("medium", "ssp245", "total", tmp_path)
    second = load_ar6_sea_level("medium", "ssp245", "total", tmp_path)

    assert requested == [AR6_SEA_LEVEL.url]
    assert (tmp_path / FOLDER / "total_ssp245_medium_confidence_values.nc").exists()
    assert not list((tmp_path / FOLDER).glob("*.part"))
    xr.testing.assert_identical(first.load(), second.load())


def test_a_projection_that_is_not_published_is_refused_before_any_download(tmp_path, serve_downloads):
    requested = serve_downloads({AR6_SEA_LEVEL.url: archive_bytes()})

    with pytest.raises(ValueError):
        load_ar6_sea_level("low", "tlim2.0win0.25", "total", tmp_path)

    assert requested == []
