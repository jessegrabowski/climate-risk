"""
JRC Global Surface Water occurrence (1984-2021, 30 m) as the maximum occurrence (0 to 100 %) inside each 250 m pixel of a unit grid (10 Dec 2026).
Used to test whether Saharan satellite "flood" pixels are salt flats or ephemeral lakes (coordinator's check). Tiles in data/raw/fine_flood/gsw (untrusted, read with -I).
Output: data/processed/fine_flood/gsw_occ_<unit>.npz (occ: uint8, max over the 250 m pixel; 0 = never seen as water or no data).
Usage: ``pixi run python -I experiments/fine_flood/gsw_occurrence.py DZA_W DZA_E TUN``
"""

import sys

from pathlib import Path

import numpy as np
import rasterio

from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

OUT = Path("data/processed/fine_flood")
GSW = Path("data/raw/fine_flood/gsw")
STRIP = 400  # output rows per pass


def main(units: list[str]) -> None:
    for u in units:
        z = np.load(OUT / f"flood_probability_v2_{u.lower()}_nafr.npz")
        ox, oy = (float(v) for v in z["origin"])
        ny, nx = z["p_median"].shape
        occ = np.zeros((ny, nx), dtype="uint8")
        for r0 in range(0, ny, STRIP):
            rows = min(STRIP, ny - r0)
            top = oy - r0 * c.STEP
            tf = rasterio.Affine(c.STEP, 0, ox, 0, -c.STEP, top)
            west, east, north, south = ox, ox + nx * c.STEP, top, top - rows * c.STEP
            part = np.zeros((rows, nx), dtype="uint8")
            for path in sorted(GSW.glob("occurrence_*.tif")):
                with rasterio.open(path) as src:
                    b = src.bounds
                    if b.right <= west or b.left >= east or b.top <= south or b.bottom >= north:
                        continue
                    w = (
                        from_bounds(
                            max(west, b.left),
                            max(south, b.bottom),
                            min(east, b.right),
                            min(north, b.top),
                            src.transform,
                        )
                        .round_offsets()
                        .round_lengths()
                    )
                    a = src.read(1, window=w)
                    a = np.where(a == 255, 0, a).astype("uint8")
                    tmp = np.zeros((rows, nx), dtype="uint8")
                    reproject(
                        a,
                        tmp,
                        src_transform=src.window_transform(w),
                        src_crs=src.crs,
                        dst_transform=tf,
                        dst_crs=src.crs,
                        resampling=Resampling.max,
                    )
                    part = np.maximum(part, tmp)
            occ[r0 : r0 + rows] = part
        np.savez_compressed(OUT / f"gsw_occ_{u.lower()}.npz", occ=occ, origin=np.array([ox, oy]), step=c.STEP)
        ok = np.isfinite(z["p_median"])
        print(
            u,
            "pixels with GSW occurrence >= 1%:",
            round(float((occ[ok] >= 1).mean()), 4),
            ">= 5%:",
            round(float((occ[ok] >= 5).mean()), 4),
            ">= 25%:",
            round(float((occ[ok] >= 25).mean()), 4),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
