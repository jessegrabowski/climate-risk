import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_risk.data.chirps import load_chirps_pentads, pentad_source, transform_chirps_pentads


def pentad_file(path, precip):
    """A year's file as published: float32 cell centers, -9999 for no estimate, time in days since 1980."""
    xr.Dataset(
        {"precip": (("time", "latitude", "longitude"), np.asarray(precip, dtype="float32"))},
        coords={
            "time": pd.to_datetime(["2005-08-26", "2005-09-01"]),
            "latitude": np.array([31.925, 31.975], dtype="float32"),
            "longitude": np.array([-92.025, -91.975, -91.925], dtype="float32"),
        },
    ).to_netcdf(
        path,
        engine="h5netcdf",
        encoding={"precip": {"_FillValue": -9999.0}, "time": {"units": "days since 1980-1-1", "dtype": "float32"}},
    )

    return path


TOTALS = [[[1, 2, 3], [4, 5, -9999]], [[6, 7, 8], [9, 10, 11]]]


def test_the_totals_keep_their_pentads_and_cell_centers_and_lose_the_fill(tmp_path):
    with xr.open_dataset(pentad_file(tmp_path / "pentads.nc", TOTALS), engine="h5netcdf") as raw:
        precip = transform_chirps_pentads(raw).load()

    assert precip["latitude"].to_numpy().tolist() == [31.925, 31.975]
    assert precip["longitude"].to_numpy().tolist() == [-92.025, -91.975, -91.925]
    assert precip.indexes["time"].equals(pd.to_datetime(["2005-08-26", "2005-09-01"]))
    np.testing.assert_array_equal(precip.to_numpy(), [[[1, 2, 3], [4, 5, np.nan]], [[6, 7, 8], [9, 10, 11]]])


def test_a_year_downloads_once_into_its_folder(tmp_path, serve_downloads):
    published = pentad_file(tmp_path / "published.nc", TOTALS).read_bytes()
    requested = serve_downloads({pentad_source(2005).url: published})
    cache_dir = tmp_path / "cache"

    first = load_chirps_pentads(2005, cache_dir)
    second = load_chirps_pentads(2005, cache_dir)

    assert (cache_dir / "chirps" / "chirps-v3.0.2005.pentads.nc").exists()
    assert float(first.sel(latitude=31.975, longitude=-91.925, time="2005-09-01")) == 11.0
    xr.testing.assert_identical(first.load(), second.load())
    assert requested == [pentad_source(2005).url]


@pytest.mark.parametrize("year", [1980, 2026])
def test_a_year_outside_the_record_is_refused_before_any_download(tmp_path, serve_downloads, year):
    requested = serve_downloads({})

    with pytest.raises(ValueError, match="1981 to 2025"):
        load_chirps_pentads(year, tmp_path)

    assert requested == []
