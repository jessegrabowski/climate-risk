"""
One row per storm-country case with every new intensity measure, and one per storm (task 2026-11-28c, parts 1-4).

    sat_near    strongest satellite (ADT-HURSAT) wind estimate within 300 km of the country's populated cells, m/s
    rain_mm     ERA5 precipitation summed over the days near the country; largest of the country's cells within 300 km
    surge_m     largest daily maximum surge at the country's coastal stations within 300 km of the track, those days
    hours, speed_ms, ib_wind    from IBTrACS, saved by cases.py
    storms.parquet: sat_life (lifetime maximum), fixes_64 and fixes_96 (satellite fixes at 64 and 96 knots or more)

Needs: cases.py, download.py (both steps) and storm_rain.py. Without the rain files, rain_mm is left empty.
Usage: ``pixi run python experiments/storm_intensity_v2/measures.py``
"""

import logging

from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import xarray as xr

from cases import COVARIATES, OUT, RADIUS_KM, SURGE, TRACKS, chord, hourly_track, neighbours, unit_vectors
from scipy.spatial import cKDTree

from climate_risk.data import adt_hursat, gtsm
from climate_risk.data.covariate_table import PolygonReducer

ADT = Path("data/raw/covariates/adt_hursat/history-files")
MATCH_KM = 150.0
MATCH_SHARE = 0.5
MATCH_FIXES = 5
HURRICANE_KT = 64.0
MAJOR_KT = 96.0
_log = logging.getLogger("storm_measures")


def storm_start(sid: str) -> date:
    return date(int(sid[:4]), 1, 1) + timedelta(days=int(sid[4:7]) - 1)


def match_by_track(sid: str, spare: dict[str, pl.DataFrame], tracks: dict) -> str | None:
    """
    The satellite file following the same path as a storm whose identifier has no file.

    The 2024 files carry provisional identifiers, so they are matched on time and place: the file with the largest
    share of fixes within 150 km of the storm's position at that time, if at least half of them (and five) are.
    """
    track = tracks[sid]
    best, best_share = None, MATCH_SHARE
    for name, fixes in spare.items():
        if abs((storm_start(name) - storm_start(sid)).days) > 15:
            continue
        seconds = fixes["time"].to_numpy().astype("datetime64[s]").astype(np.int64)
        at = np.searchsorted(track["seconds"], seconds).clip(0, len(track["seconds"]) - 1)
        in_time = np.abs(track["seconds"][at] - seconds) <= 3600
        points = unit_vectors(fixes["latitude"].to_numpy(), fixes["longitude"].to_numpy())
        close = in_time & (np.linalg.norm(points - track["points"][at], axis=1) <= chord(MATCH_KM))
        if close.sum() >= MATCH_FIXES and close.mean() >= best_share:
            best, best_share = name, float(close.mean())
    return best


def read_tracks(sids: set[str]) -> dict:
    """Hourly positions of the named IBTrACS storms."""
    out = {}
    with xr.open_dataset(TRACKS) as data:
        names = np.char.strip(data["sid"].to_numpy().astype(str))
        time, lat, lon, wind = (data[v].to_numpy() for v in ("time", "lat", "lon", "usa_wind"))
    for i in np.flatnonzero(np.isin(names, list(sids))):
        valid = ~np.isnat(time[i]) & np.isfinite(lat[i]) & np.isfinite(lon[i])
        track = hourly_track(time[i][valid], lat[i][valid], lon[i][valid], wind[i][valid])
        start = time[i][valid][0].astype("datetime64[s]").astype(np.int64)
        track["seconds"] = start + 3600 * np.arange(len(track["points"]))
        out[str(names[i])] = track
    return out


def satellite(cases: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Satellite wind per case (near the country) and per storm (lifetime)."""
    saved = np.load(COVARIATES / "tc_cells.npz")
    lon, lat = saved["longitude"], saved["latitude"]
    countries = gpd.read_file(COVARIATES / "global" / "boundaries_country.gpkg").reset_index(drop=True)
    reducer = PolygonReducer(countries.geometry, lon, lat)
    lat_rank, lon_rank = np.argsort(reducer.lat_order), np.argsort(reducer.lon_order)
    flat = lat_rank[saved["row"]] * len(lon) + lon_rank[saved["column"]]
    member = (reducer.weights[:, flat].tocsr() > 0).astype(np.float64)
    column_of = {name: i for i, name in enumerate(countries["GID_0"])}
    tree = cKDTree(unit_vectors(lat[saved["row"]], lon[saved["column"]]))

    sids = set(cases["sid"])
    without = {sid for sid in sids if not (ADT / f"{sid}.nc").exists() and int(sid[:4]) <= adt_hursat.LAST_YEAR}
    # Files not claimed by an identical identifier, from the years that have storms without one.
    years = {int(sid[:4]) for sid in without}
    spare = {
        path.stem: adt_hursat.read_storm(path)
        for path in sorted(ADT.glob("*.nc"))
        if int(path.stem[:4]) in years and path.stem not in sids
    }
    tracks = read_tracks(without)
    matched = {}
    for sid in sorted(without):
        name = match_by_track(sid, spare, tracks)
        if name is not None:
            matched[sid] = name
            del spare[name]
    _log.info("storms without a file of their own identifier %d, matched by track %d", len(without), len(matched))

    near_rows, storm_rows = [], []
    for (sid,), mine in cases.group_by(["sid"], maintain_order=True):
        path = ADT / f"{matched.get(sid, sid)}.nc"
        fixes = adt_hursat.read_storm(path) if path.exists() else None
        year = int(mine["year"][0])
        if fixes is None or fixes.is_empty():
            storm_rows.append({"sid": sid, "year": year, "sat_life": None, "fixes_64": None, "fixes_96": None})
            near_rows.extend({"case": case, "sat_near": None} for case in mine["case"])
            continue
        wind = fixes["wind_ms"].to_numpy()
        knots = wind / adt_hursat.KNOT
        storm_rows.append(
            {
                "sid": sid,
                "year": year,
                "sat_life": float(wind.max()),
                # A small margin, because winds are stored in whole knots and converted back.
                "fixes_64": int((knots >= HURRICANE_KT - 0.01).sum()),
                "fixes_96": int((knots >= MAJOR_KT - 0.01).sum()),
            }
        )
        points = unit_vectors(fixes["latitude"].to_numpy(), fixes["longitude"].to_numpy())
        near = (neighbours(tree, points, RADIUS_KM, len(flat)) @ member.T).toarray() > 0
        for case, iso in mine.select("case", "ISO").iter_rows():
            close = near[:, column_of[iso]]
            near_rows.append({"case": case, "sat_near": float(wind[close].max()) if close.any() else None})
    schema = {"case": pl.Int64, "sat_near": pl.Float64}
    storm_schema = {
        "sid": pl.String,
        "year": pl.Int64,
        "sat_life": pl.Float64,
        "fixes_64": pl.Int64,
        "fixes_96": pl.Int64,
    }
    return pl.DataFrame(near_rows, schema=schema), pl.DataFrame(storm_rows, schema=storm_schema)


def surge() -> pl.DataFrame:
    """Largest surge per case over its (station, day) pairs."""
    pairs = pl.read_parquet(OUT / "case_stations.parquet").filter(pl.col("date").dt.year() <= gtsm.LAST_YEAR)
    station_ids = np.load(OUT / "station_ids.npy")
    parts = []
    for (year,), mine in pairs.with_columns(pl.col("date").dt.year().alias("y")).group_by(["y"], maintain_order=True):
        field = gtsm.read_surge_archive(SURGE / f"surge_dailymax_{year}.zip")
        if not np.array_equal(field["stations"].to_numpy(), station_ids):
            raise ValueError(f"{year}: the surge stations differ from those the cases were built on.")
        days = field["time"].to_numpy().astype("datetime64[D]")
        day_at = np.searchsorted(days, mine["date"].to_numpy().astype("datetime64[D]"))
        values = field.transpose("time", "stations").to_numpy()[day_at, mine["station"].to_numpy()]
        parts.append(mine.select("case").with_columns(pl.Series("surge_m", values.astype(np.float64))))
        _log.info("surge %s read", year)
    return pl.concat(parts).filter(pl.col("surge_m").is_finite()).group_by("case").agg(pl.col("surge_m").max())


def rain() -> pl.DataFrame:
    """Largest cell total per case, only for cases whose every day has been read."""
    files = sorted((OUT / "rain").glob("*.parquet"))
    if not files:
        return pl.DataFrame(schema={"case": pl.Int64, "rain_mm": pl.Float64})
    needed = pl.read_parquet(OUT / "case_days.parquet").group_by("case").len("needed")
    cells = (
        pl.concat([pl.read_parquet(path) for path in files])
        .group_by("case", "row", "column")
        .agg(pl.col("rain_mm").sum(), pl.col("days").sum())
    )
    return (
        cells.join(needed, on="case")
        .filter(pl.col("days") == pl.col("needed"))
        .group_by("case")
        .agg(pl.col("rain_mm").max())
    )


def main() -> None:
    cases = pl.read_parquet(OUT / "cases.parquet")
    near, storms = satellite(cases)
    table = (
        cases.join(near, on="case", how="left").join(surge(), on="case", how="left").join(rain(), on="case", how="left")
    )
    assert table.height == cases.height
    table.write_parquet(OUT / "cases_measures.parquet")
    storms.write_parquet(OUT / "storms.parquet")
    _log.info("cases %d, storms %d", table.height, storms.height)
    _log.info(
        table.group_by((pl.col("year") // 10 * 10).alias("decade"))
        .agg(
            pl.len(),
            pl.col("sat_near").is_not_null().mean().alias("has_sat"),
            pl.col("surge_m").is_not_null().mean().alias("has_surge"),
            pl.col("rain_mm").is_not_null().mean().alias("has_rain"),
            pl.col("sat_near").mean(),
            pl.col("ib_wind").mean(),
            pl.col("surge_m").mean(),
            pl.col("rain_mm").mean(),
        )
        .sort("decade")
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    pl.Config.set_tbl_cols(12)
    main()
