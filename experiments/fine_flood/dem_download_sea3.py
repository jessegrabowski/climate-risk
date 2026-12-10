"""
Copernicus DEM GLO-30 tiles for Cambodia, Vietnam and Thailand (open AWS bucket ``copernicus-dem-30m``, no account).

Tiles are the 1 degree cells that touch the country (GADM, simplified) widened by 0.5 degrees, so streams that enter from a
neighbour (Laos, Myanmar, China) keep their upstream area. Tiles already in ``data/raw/fine_flood/cop30`` (Laos) are not
fetched again. Downloaded files go to their own new folder ``data/raw/fine_flood/cop30_sea3``; nothing is run from it.

Usage: ``pixi run python experiments/fine_flood/dem_download_sea3.py list`` (writes the tile list, downloads nothing)
       ``pixi run python experiments/fine_flood/dem_download_sea3.py get``  (downloads, resumable)
"""

import subprocess
import sys

from pathlib import Path

import geopandas as gpd
import numpy as np

from shapely.geometry import box

ROOT = Path("data/raw/fine_flood")
TARGET = ROOT / "cop30_sea3"
LISTING = Path("results/2026-12-08-fine-flood/cop30_sea3_tiles.txt")
ISOS = ["KHM", "VNM", "THA"]
MARGIN = 0.5
COP = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{n}_00_{e}_00_DEM/Copernicus_DSM_COG_10_{n}_00_{e}_00_DEM.tif"


def tile_names() -> list[str]:
    layer = gpd.read_file(
        "data/gadm/gadm_410.gpkg",
        layer="gadm_410",
        columns=["GID_0"],
        where="GID_0 IN (" + ",".join(f"'{i}'" for i in ISOS) + ")",
    )
    shape = layer.geometry.simplify(0.01).union_all().buffer(MARGIN)
    x0, y0, x1, y1 = shape.bounds
    names = []
    for lat in range(int(np.floor(y0)), int(np.ceil(y1))):
        for lon in range(int(np.floor(x0)), int(np.ceil(x1))):
            if shape.intersects(box(lon, lat, lon + 1, lat + 1)):
                names.append(f"N{lat:02d}E{lon:03d}")
    have = {p.stem for p in (ROOT / "cop30").glob("*.tif")}
    return [n for n in names if n not in have]


def fetch(name: str) -> None:
    target = TARGET / f"{name}.tif"
    if target.exists():
        return
    part = target.with_name(target.name + ".part")
    url = COP.format(n=name[:3], e=name[3:])
    done = subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "3", "-o", str(part), url])
    if done.returncode:  # a tile with no land in it is not in the bucket (HTTP 404)
        part.unlink(missing_ok=True)
        return
    part.rename(target)


def main(mode: str) -> None:
    names = tile_names()
    LISTING.write_text("\n".join(names) + "\n")
    print(len(names), "tiles to fetch, about", round(len(names) * 0.043, 1), "GB at most", flush=True)
    if mode != "get":
        return
    TARGET.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(names, 1):
        fetch(name)
        if number % 10 == 0:
            print(f"{number}/{len(names)}", flush=True)
    print("done", len(list(TARGET.glob("*.tif"))), "tiles", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "list")
