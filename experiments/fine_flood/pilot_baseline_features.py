"""
Pilot: baseline HydroRIVERS river and coast distance features and population on the 10 km cells, per country (same functions as the Morocco launcher,
``river_feature(include_medium=True)``, ``coastline_feature``, ``population_on_cells`` 2020). Cached to data/processed/fine_flood/pilot_baseline_<iso>.npz.
Usage (repo root): ``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/pilot_baseline_features.py MAR DZA``
"""

import sys
import time

from pathlib import Path

import numpy as np

sys.path.insert(
    0, "/home/jan/work/scratch"
)  # the Morocco launcher's helper modules (geo_hazard_build, geo_hazard_state)
import geo_hazard_build as b

from geo_hazard_state import coastline_feature, river_feature

from climate_risk import load_shapefile
from climate_risk.data.ghsl import population_on_cells
from climate_risk.geo.raster import build_cell_grid, dissolve_place_boundary

OUT = Path("data/processed/fine_flood")


def main(isos: list[str]) -> None:
    world = load_shapefile("world", b.CACHE)
    for iso in isos:
        t0 = time.time()
        feat = np.load(OUT / f"pilot_features_{iso.lower()}.npz")
        boundary = dissolve_place_boundary(world[world["ISO_A3"] == iso], iso3=iso)
        grid = build_cell_grid(boundary, resolution_km=b.RESOLUTION_KM)
        lon, lat = grid.cells["lon"].to_numpy(), grid.cells["lat"].to_numpy()
        assert len(lon) == len(feat["lon"]) and np.allclose(lon, feat["lon"]), (
            "grid differs from the stream-feature grid"
        )
        log_river = river_feature(boundary, grid, include_medium=True)
        print(iso, "river done", round(time.time() - t0), "s", flush=True)
        log_coast = coastline_feature(boundary, grid)
        pop = population_on_cells(grid, b.POPULATION_EPOCH, b.CACHE)
        np.savez(
            OUT / f"pilot_baseline_{iso.lower()}.npz",
            lon=lon,
            lat=lat,
            log_river=log_river,
            log_coast=log_coast,
            population=pop,
        )
        print(
            "RESULT", iso, "cells", len(lon), "people", int(pop.sum()), "seconds", round(time.time() - t0), flush=True
        )


if __name__ == "__main__":
    main(sys.argv[1:])
