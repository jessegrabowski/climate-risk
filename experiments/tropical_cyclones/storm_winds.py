"""
The wind each single storm brought to every cell it reached (CLIMADA environment, NOT pixi). Task 2026-11-27c.

As ``storm_cells.py``, which kept only which cells reached 17.5 m/s, but also keeps the wind speed there, so that the
33 m/s (64 knot) cells and each storm's strongest wind over populated cells can be read. The cells must equal the ones
``storm_cells.py`` saved.

Usage: ``micromamba run -r ~/micromamba -n climada_env python experiments/tropical_cyclones/storm_winds.py [workers]``
Output: data/processed/covariates/tc_storm_winds/<year>.npz with ``sid`` and triples ``storm``, ``cell``, ``wind``
"""

import logging
import multiprocessing as mp
import sys

from pathlib import Path

import numpy as np

from climada.hazard import Centroids, TCTracks, TropCyclone

TRACKS = Path("data/raw/covariates/ibtracs")
CELLS = Path("data/processed/covariates/tc_cells.npz")
REACHED = Path("data/processed/covariates/tc_storm_cells")
OUT = Path("data/processed/covariates/tc_storm_winds")
YEARS = range(1981, 2026)
THRESHOLD = 17.5  # m/s, 34 knots
BATCH = 20
_log = logging.getLogger("tc_storm_winds")


def one_year(year: int) -> str:
    """Compute and save the winds of each storm of one year."""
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
    sids, storm_index, cell_index, winds = [], [], [], []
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
        intensity = hazard.intensity.astype(np.float32).tocoo()
        keep = intensity.data >= THRESHOLD
        storm_index.append(intensity.row[keep].astype(np.int32) + len(sids))
        cell_index.append(intensity.col[keep].astype(np.int32))
        winds.append(intensity.data[keep])
        sids.extend(str(name) for name in hazard.event_name)
    storm_index, cell_index, winds = (np.concatenate(part) for part in (storm_index, cell_index, winds))
    saved = np.load(REACHED / f"{year}.npz")
    assert np.array_equal(np.array(sids), saved["sid"]), f"{year}: storms differ from storm_cells"
    mine_pairs = np.sort(storm_index.astype(np.int64) * 1_000_000 + cell_index)
    other_pairs = np.sort(saved["storm"].astype(np.int64) * 1_000_000 + saved["cell"])
    assert np.array_equal(mine_pairs, other_pairs), f"{year}: cells differ from storm_cells"
    partial = target.with_name(f"{year}.part.npz")
    np.savez_compressed(partial, sid=np.array(sids), storm=storm_index, cell=cell_index, wind=winds)
    partial.replace(target)
    return f"{year}: {len(mine)} storms, {int((winds >= 33.0).sum())} storm-cells at 33 m/s"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("climada").setLevel(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for message in pool.imap_unordered(one_year, YEARS):
            _log.info(message)
