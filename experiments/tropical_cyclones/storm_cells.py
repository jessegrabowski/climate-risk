"""
Which cells each single storm reached at tropical-storm force (CLIMADA environment, NOT pixi). Task 2026-11-27, 4d.

``windfields.py`` saved only the yearly maximum wind, so storms cannot be counted from its output. This repeats the same
wind model (same tracks, hourly steps, Holland 2008, same cells) and keeps, for every storm, the cells at or above
17.5 m/s. As a check, the cells reached by any storm of a year must equal the cells whose saved yearly maximum is at or
above that wind.

Usage: ``micromamba run -r ~/micromamba -n climada_env python experiments/tropical_cyclones/storm_cells.py [workers]``
Output: data/processed/covariates/tc_storm_cells/<year>.npz with ``sid`` (one per storm) and pairs ``storm`` (index
into ``sid``) and ``cell`` (index into tc_cells.npz)
"""

import logging
import multiprocessing as mp
import sys

from pathlib import Path

import numpy as np

from climada.hazard import Centroids, TCTracks, TropCyclone

TRACKS = Path("data/raw/covariates/ibtracs")
CELLS = Path("data/processed/covariates/tc_cells.npz")
ANNUAL = Path("data/processed/covariates/tc_wind")
OUT = Path("data/processed/covariates/tc_storm_cells")
YEARS = range(1981, 2026)
THRESHOLD = 17.5  # m/s, 34 knots
BATCH = 20  # storms per CLIMADA call, which keeps memory small
_log = logging.getLogger("tc_storm_cells")


def one_year(year: int) -> str:
    """Compute and save the cells reached by each storm of one year."""
    target = OUT / f"{year}.npz"
    if target.exists():
        return f"{year} already done"
    cells = np.load(CELLS)
    centroids = Centroids(lat=cells["latitude"][cells["row"]], lon=cells["longitude"][cells["column"]])
    tracks = TCTracks.from_ibtracs_netcdf(
        year_range=(year - 1, year + 1),
        estimate_missing=True,
        file_name=str((TRACKS / "IBTrACS.ALL.v04r01.nc").resolve()),
    )
    mine = [track for track in tracks.data if int(track.time.dt.year.values[0]) == year]
    sids, storm_index, cell_index = [], [], []
    for start in range(0, len(mine), BATCH):
        batch = TCTracks(mine[start : start + BATCH])
        batch.equal_timestep(1.0)
        hazard = TropCyclone.from_tracks(
            batch,
            centroids=centroids,
            model="H08",
            intensity_thres=0.1,
            ignore_distance_to_coast=True,
            max_memory_gb=0.8,
        )
        reached = (hazard.intensity.astype(np.float32) >= THRESHOLD).tocoo()
        reached.eliminate_zeros()
        storm_index.append(reached.row.astype(np.int32) + len(sids))
        cell_index.append(reached.col.astype(np.int32))
        sids.extend(str(name) for name in hazard.event_name)
    storm_index, cell_index = np.concatenate(storm_index), np.concatenate(cell_index)
    assert len(sids) == len(mine)
    saved = np.flatnonzero(np.load(ANNUAL / f"{year}.npz")["wind"] >= THRESHOLD)
    assert np.array_equal(np.unique(cell_index), saved), f"{year}: storm cells differ from the saved yearly maximum"
    partial = target.with_name(f"{year}.part.npz")
    np.savez_compressed(partial, sid=np.array(sids), storm=storm_index, cell=cell_index)
    partial.replace(target)
    return f"{year}: {len(mine)} storms, {len(np.unique(storm_index))} reached a populated cell"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("climada").setLevel(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for message in pool.imap_unordered(one_year, YEARS):
            _log.info(message)
