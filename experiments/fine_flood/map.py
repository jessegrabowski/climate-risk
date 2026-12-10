"""
The map of the fine-flood test (task 8 Dec b): one Laos district, its HAND (height above nearest drainage) and the pixels a
Global Flood Database footprint flags as flooded. The district is the one with the most flooded pixels in EVENT.

Usage: ``pixi run python experiments/fine_flood/map.py``  ->  results/2026-12-08-fine-flood/laos-district-flood-over-hand.png
"""

import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

EVENT = 3850  # DFO id: Laos, 5 Aug 2011 to 9 Jan 2012


def main() -> None:
    px = np.load("data/processed/fine_flood/pixels.npz")
    adm2 = c.laos_units(2)
    event = next(e for e in c.gfd_events() if e["dfo"] == EVENT)
    cut = c.read_laos(event["path"])
    flooded = (cut["bands"]["flooded"] > 0) & (cut["bands"]["jrc_perm_water"] != 1) & px["usable"]
    counts = np.bincount(px["district"][flooded], minlength=len(adm2) + 1)
    counts[0] = 0
    number = int(counts.argmax())
    inside = px["district"] == number
    rows, cols = np.nonzero(inside)
    sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    hand = np.where(inside, np.log1p(np.clip(px["hand_m"], 0, None)), np.nan)[sl]
    water = np.where(flooded & inside, 1.0, np.nan)[sl]
    river = np.where(px["river_distance_m"] <= 250, 1.0, np.nan)[sl] * np.where(inside, 1.0, np.nan)[sl]
    west = c.ORIGIN[0] + cols.min() * c.STEP
    north = c.ORIGIN[1] - rows.min() * c.STEP
    extent = (west, west + hand.shape[1] * c.STEP, north - hand.shape[0] * c.STEP, north)

    fig, ax = plt.subplots(figsize=(8, 8))
    image = ax.imshow(hand, extent=extent, cmap="viridis_r", interpolation="nearest")
    ax.imshow(river, extent=extent, cmap="Blues", vmin=0, vmax=2, interpolation="nearest")
    ax.imshow(water, extent=extent, cmap="autumn", alpha=0.75, interpolation="nearest")
    fig.colorbar(
        image,
        ax=ax,
        shrink=0.7,
        label="log(1 + height above nearest drainage, m): yellow = low, near a stream; purple = high above it",
    )
    name = adm2.iloc[number - 1]["name"]
    ax.set_title(
        f"{name} district, Laos: {int(np.nansum(water))} satellite-flooded pixels (red) over height above drainage\n"
        f"light blue lines = HydroRIVERS; footprint {event['start']} to {event['end']}",
        fontsize=9,
    )
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    fig.tight_layout()
    fig.savefig(c.RESULTS / "laos-district-flood-over-hand.png", dpi=150)
    print(name, int(counts[number]))


if __name__ == "__main__":
    main()
