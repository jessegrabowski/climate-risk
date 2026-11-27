"""
Basin and category of every storm, and CLIMADA's Knutson table (CLIMADA environment, NOT pixi). Task 27 Nov b, 5.

Also checks the per-degree form used by ``emulator.py``, factor = (1 + k/100) ** (dT/2), against CLIMADA's own
``get_knutson_scaling_factor`` at its RCP warming paths.

Usage: ``micromamba run -r ~/micromamba -n climada_env python experiments/emulator/storm_attrs.py``
Output: data/processed/covariates/tc_storm_attributes.npz
"""

import logging

from pathlib import Path

import numpy as np

from climada.hazard import TCTracks
from climada.hazard.tc_clim_change import (
    MAP_BASINS_NAMES,
    get_gmst_info,
    get_knutson_data,
    get_knutson_scaling_factor,
)

TRACKS = Path("data/raw/covariates/ibtracs/IBTrACS.ALL.v04r01.nc")
OUT = Path("data/processed/covariates/tc_storm_attributes.npz")

logging.getLogger("climada").setLevel(logging.ERROR)
sid, basin, category = [], [], []
for year in range(1981, 2026):
    tracks = TCTracks.from_ibtracs_netcdf(
        year_range=(year - 1, year + 1), estimate_missing=True, file_name=str(TRACKS.resolve())
    )
    for track in tracks.data:
        if int(track.time.dt.year.values[0]) == year:
            sid.append(str(track.attrs["sid"]))
            basin.append(str(track.basin.values[0]))
            category.append(int(track.attrs["category"]))

table = get_knutson_data()  # variables x basins x percentiles; variables 0 = all storms (cat05), 1 = cat45
basins = sorted(MAP_BASINS_NAMES, key=MAP_BASINS_NAMES.get)
np.savez(
    OUT,
    sid=np.array(sid),
    basin=np.array(basin),
    category=np.array(category),
    knutson_basins=np.array(basins),
    knutson_all=table[0],
    knutson_cat45=table[1],
)
print(f"{len(sid)} storms", flush=True)

gmst = get_gmst_info()
years = np.arange(gmst["gmst_start_year"], gmst["gmst_end_year"] + 1)
worst = 0.0
for position, name in enumerate(basins):
    official = get_knutson_scaling_factor("cat05", "50", name, baseline=(1981, 2022)).loc[2050, "4.5"]
    path = gmst["gmst_data"][gmst["rcps"].index("4.5")]
    warming = path[(years >= 2045) & (years <= 2055)].mean() - path[(years >= 1981) & (years <= 2022)].mean()
    mine = 100 * ((1 + table[0][position][2] / 100) ** (warming / 2) - 1)
    worst = max(worst, abs(mine - official))
    print(f"{name}: CLIMADA {official:.2f}%  per-degree form {mine:.2f}%  (warming {warming:.2f} C)", flush=True)
print(f"largest difference {worst:.2f} percentage points", flush=True)
