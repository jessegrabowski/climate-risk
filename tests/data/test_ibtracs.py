from climate_risk.data.ibtracs import IBTRACS, ibtracs_tracks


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
