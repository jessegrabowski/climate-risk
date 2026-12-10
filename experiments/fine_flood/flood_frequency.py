"""
How often each Laos pixel is flagged flooded across the events of the pixel table (task 8 Dec b, robustness input).

A pixel that is "flooded" in most events that observed it is permanent or near-permanent water (a reservoir, a wetland,
a channel) that the footprints' permanent-water layer missed. ``model.py --drop-persistent`` leaves such pixels out.

Usage: ``pixi run python experiments/fine_flood/flood_frequency.py``  ->  data/processed/fine_flood/flood_frequency.npz
"""

import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

OUT = Path("data/processed/fine_flood")


def main() -> None:
    kept = {int(x) for x in np.load(OUT / "pixel_events.npz")["dfo"]}
    flooded = np.zeros((c.NY, c.NX), "int16")
    observed = np.zeros((c.NY, c.NX), "int16")
    for event in c.gfd_events():
        if event["dfo"] not in kept:
            continue
        bands = c.read_laos(event["path"])["bands"]
        seen = np.isfinite(bands["flooded"]) & (bands["clear_views"] > 0) & (bands["jrc_perm_water"] != 1)
        observed += seen
        flooded += seen & (bands["flooded"] > 0)
    np.savez_compressed(OUT / "flood_frequency.npz", flooded=flooded, observed=observed)
    share = flooded / np.maximum(observed, 1)
    print("pixels flooded in at least half of >= 4 observing events:", int(((observed >= 4) & (share >= 0.5)).sum()))


if __name__ == "__main__":
    main()
