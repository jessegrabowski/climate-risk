from datetime import datetime

import numpy as np
import xarray as xr

from polars.testing import assert_frame_equal

from climate_risk.data.adt_hursat import (
    ADT_HURSAT_STORMS,
    load_adt_hursat,
    storm_source,
    transform_adt_hursat_storm,
    transform_storm_list,
)

# The head of the published list: a byte-order mark, padded identifiers, and columns the loader ignores.
STORM_LIST = (
    "\ufeffADT-HURSAT SID ,ALT SID IBTrACS,ATCF ID   ,Names and sources in IBTrACS\n"
    "2005236N23285  ,               ,al122005  ,KATRINA[hurdat_atl] = KATRINA[atcf]\n"
    "2013306N07162  ,               ,wp312013  ,HAIYAN[cma] = YOLANDA[td9635]\n"
)


def history_file(times: list[str], winds: list[float]) -> xr.Dataset:
    """A storm's history file as published, with dates like ``2005AUG23`` and clocks like ``174500``."""
    stamps = [datetime.fromisoformat(time) for time in times]
    return xr.Dataset(
        {
            "Date": ("numRecs", np.array([stamp.strftime("%Y%b%d").upper() for stamp in stamps])),
            "Time": ("numRecs", np.array([stamp.strftime("%H%M%S") for stamp in stamps])),
            "Lat": ("numRecs", np.full(len(times), 23.1, dtype="float32")),
            "Lon": ("numRecs", np.full(len(times), -75.1, dtype="float32")),
            "WindSpeed": ("numRecs", np.array(winds, dtype="float32")),
            "MSLP": ("numRecs", np.where(np.isnan(winds), np.nan, 1000.0).astype("float32")),
        }
    )


def test_the_storm_list_yields_the_padded_identifiers_in_order():
    assert transform_storm_list(STORM_LIST) == ["2005236N23285", "2013306N07162"]


def test_a_storm_listed_under_two_basins_is_read_once():
    """Nadine crossed Central America into the eastern Pacific as Kristy, and the list names both."""
    crossing = (
        "2024291N14279  ,2024293N17275  ,bal152024 ,NADINE[hurdat_atl] = bal152024[atcf]\n"
        "2024291N14279  ,2024296N13260  ,bep122024 ,KRISTY[hurdat_epa] = bep122024[atcf]\n"
    )

    assert transform_storm_list(STORM_LIST + crossing) == ["2005236N23285", "2013306N07162", "2024291N14279"]


def test_each_fix_is_stamped_and_keeps_the_published_measures():
    fixes = transform_adt_hursat_storm(
        history_file(["2005-08-23T17:45", "2005-08-24T02:45"], [30, 35]), "2005236N23285"
    )

    assert fixes.rows() == [
        ("2005236N23285", datetime(2005, 8, 23, 17, 45), 23.100000381469727, -75.0999984741211, 30.0, 1000.0),
        ("2005236N23285", datetime(2005, 8, 24, 2, 45), 23.100000381469727, -75.0999984741211, 35.0, 1000.0),
    ]


def test_a_clock_written_without_its_leading_zero_still_parses():
    raw = history_file(["2005-08-24T02:45"], [35]).assign(Time=("numRecs", np.array(["24500"])))

    assert transform_adt_hursat_storm(raw, "2005236N23285")["time"].to_list() == [datetime(2005, 8, 24, 2, 45)]


def test_a_clock_past_midnight_rolls_over_into_the_next_day():
    """Storm 1994306N23313 stamps a fix ``1994NOV07 255000``, between fixes at 00:30 and 06:30 on 8 November."""
    raw = history_file(["1994-11-07T00:00"], [82]).assign(Time=("numRecs", np.array(["255000"])))

    assert transform_adt_hursat_storm(raw, "1994306N23313")["time"].to_list() == [datetime(1994, 11, 8, 1, 50)]


def test_a_fix_without_an_estimate_keeps_its_row_with_null_measures():
    fixes = transform_adt_hursat_storm(history_file(["2005-08-29T11:45"], [np.nan]), "2005236N23285")

    assert fixes.select("WindSpeed", "MSLP").rows() == [(None, None)]


def test_the_listed_storms_load_into_one_frame_from_their_own_folder(tmp_path, serve_downloads):
    published = tmp_path / "published.nc"
    history_file(["2005-08-23T17:45"], [30]).to_netcdf(published, engine="h5netcdf")
    first_storm = published.read_bytes()
    history_file(["2013-11-02T05:32", "2013-11-02T08:32"], [25, 28]).to_netcdf(published, engine="h5netcdf")
    second_storm = published.read_bytes()

    serve_downloads(
        {
            ADT_HURSAT_STORMS.url: STORM_LIST.encode("utf-8"),
            storm_source("2005236N23285").url: first_storm,
            storm_source("2013306N07162").url: second_storm,
        }
    )
    cache_dir = tmp_path / "cache"

    fixes = load_adt_hursat(cache_dir)

    assert fixes.group_by("sid", maintain_order=True).len().rows() == [("2005236N23285", 1), ("2013306N07162", 2)]
    assert storm_source("2013306N07162").path(cache_dir / "adt_hursat").exists()


def test_a_warm_frame_survives_the_storm_files_being_deleted(tmp_path, serve_downloads):
    published = tmp_path / "published.nc"
    history_file(["2005-08-23T17:45"], [30]).to_netcdf(published, engine="h5netcdf")
    one_storm = STORM_LIST.rsplit("2013306N07162", 1)[0]
    requested = serve_downloads(
        {ADT_HURSAT_STORMS.url: one_storm.encode("utf-8"), storm_source("2005236N23285").url: published.read_bytes()}
    )
    cache_dir = tmp_path / "cache"
    first = load_adt_hursat(cache_dir)

    for path in (cache_dir / "adt_hursat").iterdir():
        path.unlink()

    assert_frame_equal(load_adt_hursat(cache_dir), first)
    assert first.height == 1
    assert len(requested) == 2


def test_force_reload_downloads_the_storm_files_again(tmp_path, serve_downloads):
    """NCEI could reissue a storm under the same name, and the cache key does not change with the file."""
    one_storm = STORM_LIST.rsplit("2013306N07162", 1)[0]
    published = tmp_path / "published.nc"
    history_file(["2005-08-23T17:45"], [30]).to_netcdf(published, engine="h5netcdf")
    serve_downloads(
        {ADT_HURSAT_STORMS.url: one_storm.encode("utf-8"), storm_source("2005236N23285").url: published.read_bytes()}
    )
    cache_dir = tmp_path / "cache"
    load_adt_hursat(cache_dir)

    history_file(["2005-08-23T17:45"], [45]).to_netcdf(published, engine="h5netcdf")
    serve_downloads({storm_source("2005236N23285").url: published.read_bytes()})

    assert load_adt_hursat(cache_dir, force_reload=True)["WindSpeed"].to_list() == [45.0]
