from datetime import datetime

import numpy as np
import polars as pl
import xarray as xr

from polars.testing import assert_frame_equal

from climate_risk.data.ibtracs import IBTRACS, ibtracs_tracks, load_ibtracs, transform_ibtracs


def published_tracks() -> xr.Dataset:
    """Two storms in the file's storm-by-point layout. The second has two points and one slot of padding, crosses the
    dateline, and has a point where no agency reported a wind."""
    nat = np.datetime64("NaT", "ns")
    return xr.Dataset(
        {
            "sid": ("storm", np.array([b"2020200N10150", b"2020100S10170"])),
            "name": ("storm", np.array([b"ALPHA", b"UNNAMED"])),
            "season": ("storm", np.array([2020.0, 2020.0], dtype="float32")),
            "track_type": ("storm", np.array([b"main", b"PROVISIONAL"])),
            "basin": (("storm", "date_time"), np.array([[b"WP", b"WP", b"WP"], [b"SP", b"SP", b""]])),
            "time": (
                ("storm", "date_time"),
                np.array(
                    [
                        ["2020-07-18T00:00", "2020-07-18T03:00", "2020-07-18T06:00"],
                        ["2020-04-09T00:00", "2020-04-09T06:00", nat],
                    ],
                    dtype="datetime64[ns]",
                ),
            ),
            "lat": (("storm", "date_time"), np.array([[10, 11, 12], [-10, -11, np.nan]], dtype="float32")),
            "lon": (("storm", "date_time"), np.array([[150, 151, 152], [179.5, 180.5, np.nan]], dtype="float32")),
            "usa_wind": (("storm", "date_time"), np.array([[35, 40, 45], [np.nan, 30, np.nan]], dtype="float32")),
            "wmo_wind": (("storm", "date_time"), np.array([[30, 35, 40], [np.nan, 25, np.nan]], dtype="float32")),
        }
    )


def test_each_track_point_becomes_a_row_and_the_padding_is_dropped():
    points = transform_ibtracs(published_tracks())

    assert points.select("sid", "name", "season", "track_type", "basin", "time").rows()[:3] == [
        ("2020100S10170", "UNNAMED", 2020, "PROVISIONAL", "SP", datetime(2020, 4, 9, 0)),
        ("2020100S10170", "UNNAMED", 2020, "PROVISIONAL", "SP", datetime(2020, 4, 9, 6)),
        ("2020200N10150", "ALPHA", 2020, "main", "WP", datetime(2020, 7, 18, 0)),
    ]
    assert points.height == 5


def test_a_time_decoded_with_float_noise_is_rounded_to_the_second():
    """The file stores time as float days since 1858, so decoding a 12:00 position gives 12:00:00.00004."""
    noisy = published_tracks()
    noisy["time"][0, 0] = np.datetime64("2020-07-18T00:00:00.000039936", "ns")

    assert transform_ibtracs(noisy).filter(pl.col("sid") == "2020200N10150")["time"][0] == datetime(2020, 7, 18)


def test_a_longitude_past_the_dateline_is_wrapped():
    """IBTrACS keeps counting past 180 as a track crosses the dateline, so 180.5 is 179.5 degrees west."""
    points = transform_ibtracs(published_tracks())

    assert points.filter(pl.col("sid") == "2020100S10170")["lon"].to_list() == [179.5, -179.5]


def test_an_unreported_wind_is_null():
    points = transform_ibtracs(published_tracks())

    assert points.filter(pl.col("sid") == "2020100S10170")["usa_wind"].to_list() == [None, 30.0]


def test_the_file_lands_at_the_top_of_the_cache_under_its_published_name(tmp_path, serve_downloads):
    """CLIMADA opens the path it is given, so the path is the whole contract."""
    serve_downloads({IBTRACS.url: b"tracks"})

    assert ibtracs_tracks(tmp_path) == tmp_path / "IBTrACS.ALL.v04r01.nc"


def test_a_cached_file_is_returned_without_a_download(tmp_path, serve_downloads):
    requested = serve_downloads({IBTRACS.url: b"tracks"})
    ibtracs_tracks(tmp_path)
    ibtracs_tracks(tmp_path)

    assert requested == [IBTRACS.url]


def test_force_reload_downloads_the_updated_file(tmp_path, serve_downloads):
    """NOAA updates the file under the same name, and refreshing is the only way to pick new storms up."""
    serve_downloads({IBTRACS.url: b"tracks"})
    ibtracs_tracks(tmp_path)

    requested = serve_downloads({IBTRACS.url: b"tracks and a new storm"})

    assert ibtracs_tracks(tmp_path, force_reload=True).read_bytes() == b"tracks and a new storm"
    assert requested == [IBTRACS.url, IBTRACS.url]


def test_a_warm_frame_survives_the_raw_download_being_deleted(tmp_path, serve_downloads):
    published = tmp_path / "published.nc"
    published_tracks().to_netcdf(published)
    requested = serve_downloads({IBTRACS.url: published.read_bytes()})
    cache_dir = tmp_path / "cache"

    first = load_ibtracs(cache_dir)
    IBTRACS.path(cache_dir).unlink()

    assert_frame_equal(load_ibtracs(cache_dir), first)
    assert first.height == 5
    assert requested == [IBTRACS.url]


def test_force_reload_rebuilds_the_frame_from_the_updated_file(tmp_path, serve_downloads):
    """The cache key does not change with the file, so a warm frame would otherwise hide the new download."""
    published = tmp_path / "published.nc"
    published_tracks().isel(storm=[0]).to_netcdf(published)
    serve_downloads({IBTRACS.url: published.read_bytes()})
    cache_dir = tmp_path / "cache"
    load_ibtracs(cache_dir)

    published_tracks().to_netcdf(published)
    serve_downloads({IBTRACS.url: published.read_bytes()})

    assert load_ibtracs(cache_dir, force_reload=True)["sid"].unique().sort().to_list() == [
        "2020100S10170",
        "2020200N10150",
    ]
