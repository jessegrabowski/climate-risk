"""
Where and when each physical storm was near each country (task 2026-11-28c).

A case is a (storm, country) pair of the 27c physical set: the storm reached 17.5 m/s over a populated 0.25-degree cell
of the country. IBTrACS tracks are interpolated to hourly steps. A track point is near the country when a populated cell
of the country lies within 300 km of it. Saved per case:

    hours      number of hourly track points near the country
    speed_ms   mean forward speed of the storm over those points
    ib_wind    strongest IBTrACS (US agencies, 1-minute) wind over those points, m/s
    days       the UTC dates of those points
    cells      the country's populated cells within 300 km of any of those points (for rain)
    stations   per date, the country's coastal surge stations within 300 km of that date's points

A surge station belongs to a country when a populated cell of the country is within 30 km of it.

Needs the surge archive of any one year (for the station positions).
Usage: ``pixi run python experiments/storm_intensity_v2/cases.py``
"""

import logging

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import xarray as xr

from scipy import sparse
from scipy.spatial import cKDTree

from climate_risk.data import gtsm
from climate_risk.data.covariate_table import PolygonReducer

COVARIATES = Path("data/processed/covariates")
OUT = COVARIATES / "storm_v2"
TRACKS = Path("data/raw/covariates/ibtracs/IBTrACS.ALL.v04r01.nc")
SURGE = Path("data/raw/covariates/gtsm")
YEARS = range(1981, 2026)
RADIUS_KM = 300.0
COAST_KM = 30.0
EARTH_KM = 6371.0
KNOT = 0.514444
_log = logging.getLogger("storm_cases")


def unit_vectors(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(latitude), np.radians(longitude)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def chord(km: float) -> float:
    """Straight-line distance on the unit sphere matching a distance along the surface."""
    return float(2 * np.sin(km / EARTH_KM / 2))


def neighbours(tree: cKDTree, points: np.ndarray, km: float, n_targets: int) -> sparse.csr_matrix:
    """Sparse points x targets matrix, one where a target is within ``km`` of the point."""
    found = tree.query_ball_point(points, chord(km))
    rows = np.repeat(np.arange(len(points)), [len(hit) for hit in found])
    columns = np.fromiter((j for hit in found for j in hit), dtype=np.int64, count=len(rows))
    return sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(points), n_targets))


def hourly_track(time: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, wind: np.ndarray) -> dict:
    """Interpolate one storm's fixes to hourly points, with the forward speed at each."""
    seconds = time.astype("datetime64[s]").astype(np.int64).astype(float)
    grid = np.arange(seconds[0], seconds[-1] + 1, 3600.0)
    lat = np.interp(grid, seconds, latitude)
    lon = np.interp(grid, seconds, np.degrees(np.unwrap(np.radians(longitude))))
    lon = (lon + 180) % 360 - 180
    known = np.isfinite(wind)
    speed_wind = np.full(len(grid), np.nan)
    if known.any():
        inside = (grid >= seconds[known][0]) & (grid <= seconds[known][-1])
        speed_wind[inside] = np.interp(grid[inside], seconds[known], wind[known]) * KNOT
    points = unit_vectors(lat, lon)
    if len(grid) > 1:
        step = 2 * np.arcsin(np.clip(np.linalg.norm(np.diff(points, axis=0), axis=1) / 2, 0, 1)) * EARTH_KM / 3.6
        speed = np.concatenate([step[:1], (step[:-1] + step[1:]) / 2, step[-1:]])
    else:
        speed = np.full(1, np.nan)
    date = grid.astype(np.int64).astype("datetime64[s]").astype("datetime64[D]")
    return {"points": points, "speed": speed, "wind": speed_wind, "date": date}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    saved = np.load(COVARIATES / "tc_cells.npz")
    lon, lat = saved["longitude"], saved["latitude"]
    cell_lat, cell_lon = lat[saved["row"]], lon[saved["column"]]
    n_cells = len(cell_lat)
    countries = gpd.read_file(COVARIATES / "global" / "boundaries_country.gpkg").reset_index(drop=True)
    reducer = PolygonReducer(countries.geometry, lon, lat)
    lat_rank, lon_rank = np.argsort(reducer.lat_order), np.argsort(reducer.lon_order)
    flat = lat_rank[saved["row"]] * len(lon) + lon_rank[saved["column"]]
    member = (reducer.weights[:, flat].tocsr() > 0).astype(np.float64)  # countries x cells
    iso = countries["GID_0"].to_numpy()
    cell_tree = cKDTree(unit_vectors(cell_lat, cell_lon))

    stations = gtsm.read_surge_archive(sorted(SURGE.glob("surge_dailymax_*.zip"))[0])
    station_points = unit_vectors(
        stations["station_y_coordinate"].to_numpy(), stations["station_x_coordinate"].to_numpy()
    )
    station_country = (neighbours(cell_tree, station_points, COAST_KM, n_cells) @ member.T).tocsc()  # st x countries
    station_tree = cKDTree(station_points)
    np.save(OUT / "station_ids.npy", stations["stations"].to_numpy())

    with xr.open_dataset(TRACKS) as data:
        names = np.char.strip(data["sid"].to_numpy().astype(str))
        track_time = data["time"].to_numpy()
        track_lat = data["lat"].to_numpy()
        track_lon = data["lon"].to_numpy()
        track_wind = data["usa_wind"].to_numpy()
    index = {name: i for i, name in enumerate(names)}

    cases, case_days, case_cells, case_stations = [], [], [], []
    for year in YEARS:
        winds = np.load(COVARIATES / "tc_storm_winds" / f"{year}.npz")
        hits = sparse.csr_matrix(
            (np.ones(len(winds["storm"])), (winds["storm"], winds["cell"])), shape=(len(winds["sid"]), n_cells)
        )
        reached = ((hits @ member.T) > 0).toarray()
        for storm, name in enumerate(winds["sid"].astype(str)):
            hit_countries = np.flatnonzero(reached[storm])
            if not len(hit_countries):
                continue
            i = index[name]
            valid = ~np.isnat(track_time[i]) & np.isfinite(track_lat[i]) & np.isfinite(track_lon[i])
            track = hourly_track(track_time[i][valid], track_lat[i][valid], track_lon[i][valid], track_wind[i][valid])
            near_cells = neighbours(cell_tree, track["points"], RADIUS_KM, n_cells)
            near_country = (near_cells @ member.T).toarray() > 0  # points x countries
            near_stations = neighbours(station_tree, track["points"], RADIUS_KM, len(station_points))
            for c in hit_countries:
                case = len(cases)
                near = np.flatnonzero(near_country[:, c])
                wind = track["wind"][near]
                cases.append(
                    {
                        "case": case,
                        "sid": name,
                        "year": year,
                        "ISO": iso[c],
                        "hours": len(near),
                        "speed_ms": float(np.nanmean(track["speed"][near])) if len(near) else None,
                        "ib_wind": float(np.nanmax(wind)) if np.isfinite(wind).any() else None,
                    }
                )
                if not len(near):
                    continue
                mine = member[c].indices
                within = np.asarray(near_cells[near][:, mine].sum(axis=0)).ravel() > 0
                case_cells.append(np.column_stack([np.full(within.sum(), case), mine[within]]))
                coast = station_country[:, c].indices
                dates = track["date"][near]
                for date in np.unique(dates):
                    case_days.append((case, date))
                    if len(coast):
                        todays = near[dates == date]
                        close = np.asarray(near_stations[todays][:, coast].sum(axis=0)).ravel() > 0
                        found = coast[close]
                        if len(found):
                            day = np.full(len(found), date.astype(np.int64))
                            case_stations.append(np.column_stack([np.full(len(found), case), day, found]))
        _log.info("%d done, %d cases so far", year, len(cases))

    pl.DataFrame(cases).write_parquet(OUT / "cases.parquet")
    pl.DataFrame({"case": [c for c, _ in case_days], "date": np.array([d for _, d in case_days])}).write_parquet(
        OUT / "case_days.parquet"
    )
    cells = np.concatenate(case_cells)
    pl.DataFrame(
        {"case": cells[:, 0], "row": saved["row"][cells[:, 1]], "column": saved["column"][cells[:, 1]]}
    ).write_parquet(OUT / "case_cells.parquet")
    pairs = np.concatenate(case_stations)
    pl.DataFrame(
        {"case": pairs[:, 0], "date": pairs[:, 1].astype("datetime64[D]"), "station": pairs[:, 2]}
    ).write_parquet(OUT / "case_stations.parquet")
    _log.info("cases %d, station-days %d, cells %d", len(cases), len(pairs), len(cells))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
