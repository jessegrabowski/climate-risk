"""
Modelled tropical-cyclone winds on a cell lattice, from IBTrACS tracks and CLIMADA (optional dependency).

CLIMADA is not installed in the project's pixi environment; its own dependency stack conflicts with it. Install it
in a separate environment (for example ``micromamba create -n climada_env -c conda-forge climada``) and run
:func:`annual_maximum_wind` there, saving the result to disk; everything else in the package reads those files. The
import is lazy, so importing this module never needs CLIMADA.

The wind of a storm is modelled with the Holland (2008) parametric model (CLIMADA ``TropCyclone``, model ``"H08"``)
from tracks read with ``TCTracks.from_ibtracs_netcdf`` (winds rescaled to one-minute sustained; missing pressure or wind
filled with CLIMADA's relations) and interpolated to hourly steps. Each storm belongs to the calendar year its track
starts in.
"""

from pathlib import Path

import numpy as np

KNOTS_34 = 17.5  # m/s
KNOTS_64 = 33.0  # m/s
BATCH = 20  # storms per CLIMADA call, which keeps memory small


def annual_maximum_wind(
    tracks_file: Path, year: int, latitudes: np.ndarray, longitudes: np.ndarray, *, batch: int = BATCH
) -> tuple[np.ndarray, int]:
    """
    The strongest modelled wind each cell got from any storm that began in ``year``.

    Parameters
    ----------
    tracks_file : Path
        IBTrACS v04r01 NetCDF file (``IBTrACS.ALL.v04r01.nc``).
    year : int
        Calendar year of the first track point of each storm counted.
    latitudes, longitudes : array of float
        Cell centres, one pair per cell, same length.
    batch : int
        Storms per CLIMADA call.

    Returns
    -------
    wind : array of float32
        Annual maximum wind per cell in m/s; 0 where no storm came near.
    storms : int
        Number of storms of the year.
    """
    from climada.hazard import Centroids, TCTracks, TropCyclone  # separate environment, see the module docstring

    centroids = Centroids(lat=np.asarray(latitudes), lon=np.asarray(longitudes))
    tracks = TCTracks.from_ibtracs_netcdf(
        year_range=(year - 1, year + 1), estimate_missing=True, file_name=str(Path(tracks_file).resolve())
    )
    mine = [track for track in tracks.data if int(track.time.dt.year.values[0]) == year]
    strongest = np.zeros(len(centroids.lat), dtype=np.float32)
    for start in range(0, len(mine), batch):
        group = TCTracks(mine[start : start + batch])
        group.equal_timestep(1.0)
        hazard = TropCyclone.from_tracks(
            group,
            centroids=centroids,
            model="H08",
            intensity_thres=0.1,  # near zero, so weak winds are kept
            ignore_distance_to_coast=True,
            max_memory_gb=0.8,
        )
        peak = np.asarray(hazard.intensity.max(axis=0).todense()).ravel()
        strongest = np.maximum(strongest, peak.astype(np.float32))
    return strongest, len(mine)


def threshold_fields(wind: np.ndarray, thresholds: dict[str, float]) -> dict[str, np.ndarray]:
    """The wind and one 0/1 float32 flag per named threshold, true where the wind is at or above it."""
    return {"tc_wind": wind.astype(np.float32)} | {
        name: (wind >= limit).astype(np.float32) for name, limit in thresholds.items()
    }
