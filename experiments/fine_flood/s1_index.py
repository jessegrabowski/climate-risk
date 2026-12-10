"""
Index of the Global Flood Monitoring (Sentinel-1, 20 m) scenes ordered for the Laos test (task 8 Dec c).

One row per observed-flood-extent file (tile x acquisition): date, tile, valid pixels (outside the satellite swath = 255),
share excluded by the exclusion mask, flooded pixels, and flooded pixels that sit inside the exclusion mask (should be 0).
Run: ``pixi run python -I experiments/fine_flood/s1_index.py``  Output: results/2026-12-08-fine-flood/s1_scene_index.csv
"""

import re
import sys

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
import rasterio

GFM = Path("data/raw/fine_flood/gfm")
OUT = Path("results/2026-12-08-fine-flood/s1_scene_index.csv")
FLOOD = re.compile(r"AS_(E\d+N\d+T3)_ENSEMBLE_FLOOD_(\d{8})T(\d{6})_VV_AS020M_.*\.tif")


def scan(args: tuple[str, str]) -> dict:
    flood_path, excl_path = args
    name = Path(flood_path).name
    tile, day, time = FLOOD.fullmatch(name).groups()
    with rasterio.open(flood_path) as f:
        fl = f.read(1)
        left, bottom, right, top = f.bounds
    row = dict(
        path=flood_path,
        tile=tile,
        day=day,
        time=time,
        west=left,
        south=bottom,
        east=right,
        north=top,
        valid=int((fl != 255).sum()),
        flooded=int((fl == 1).sum()),
    )
    if Path(excl_path).exists():
        with rasterio.open(excl_path) as e:
            ex = e.read(1)
            ex_bounds = e.bounds
        h, w = min(fl.shape[0], ex.shape[0]), min(fl.shape[1], ex.shape[1])
        row["shape_mismatch"] = fl.shape != ex.shape
        fl, ex = fl[:h, :w], ex[:h, :w]  # a one-pixel difference at the edge is cropped to the common top-left part
        row.update(
            excluded=int(((ex == 1) & (fl != 255)).sum()),
            flooded_in_excl=int(((fl == 1) & (ex == 1)).sum()),
            excl_present=True,
        )
    else:
        row.update(excluded=-1, flooded_in_excl=-1, excl_present=False, shape_mismatch=False)
    return row


def main() -> None:
    jobs = []
    for p in sorted(GFM.glob("order*/*/AS_*_ENSEMBLE_FLOOD_*.tif")):
        jobs.append((str(p), str(p).replace("_ENSEMBLE_FLOOD_", "_ENSEMBLE_EXCLAYER_")))
    print(len(jobs), "flood files", flush=True)
    with ProcessPoolExecutor(6) as pool:
        rows = []
        for i, r in enumerate(pool.map(scan, jobs, chunksize=4)):
            rows.append(r)
            if i % 50 == 0:
                print(i, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    sys.exit(main())
