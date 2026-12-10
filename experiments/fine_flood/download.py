"""
Download the public inputs of the fine-flood test (task 8 Dec b):

* Global Flood Database v3 footprints whose bounding box overlaps Laos (anonymous Google Cloud Storage bucket ``gfd_v3``,
  ~1.5 GB).
* Copernicus DEM GLO-30 tiles (1 degree, ~30 m) covering Laos, from the open AWS bucket ``copernicus-dem-30m`` (~3.5 GB, no
  account; (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European
  Union and ESA). It is a surface model, so forest canopy raises it a little: HAND on it is a bit smoother in forest than on
  a bare-earth model. FABDEM (bare-earth, Hawker et al. 2022) was tried first, but the University of Bristol server served
  about 1 kB/s, so the download was abandoned.

Needs ``results/2026-12-08-fine-flood/gfd_v3_bounds.json`` (bucket listing with each file's bounds). Existing files are
skipped, so the script can be rerun after an interruption (curl continues partial files).

Usage: ``pixi run python experiments/fine_flood/download.py``  ->  data/raw/fine_flood/{gfd_v3,cop30}/
"""

import json
import subprocess

from pathlib import Path

ROOT = Path("data/raw/fine_flood")
BOUNDS = Path("results/2026-12-08-fine-flood/gfd_v3_bounds.json")
LAOS_BOX = (100.0, 13.9, 107.7, 22.5)  # lon_min, lat_min, lon_max, lat_max, with a margin around the country
GFD_URL = "https://storage.googleapis.com/gfd_v3/"
COP = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{n}_00_{e}_00_DEM/Copernicus_DSM_COG_10_{n}_00_{e}_00_DEM.tif"


def overlaps(b: list[float]) -> bool:
    return not (b[2] < LAOS_BOX[0] or b[0] > LAOS_BOX[2] or b[3] < LAOS_BOX[1] or b[1] > LAOS_BOX[3])


def fetch(url: str, target: Path, *, optional: bool = False) -> None:
    if target.exists():
        return
    part = target.with_name(target.name + ".part")
    done = subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "3", "-o", str(part), url])
    if done.returncode and optional:  # a tile with no land in it is not in the bucket
        part.unlink(missing_ok=True)
        return
    done.check_returncode()
    part.rename(target)


def main() -> None:
    rows = [r for r in json.loads(BOUNDS.read_text()) if "bounds" in r and overlaps(r["bounds"])]
    (ROOT / "gfd_v3").mkdir(parents=True, exist_ok=True)
    (ROOT / "cop30").mkdir(parents=True, exist_ok=True)
    for number, row in enumerate(rows, 1):
        fetch(GFD_URL + row["name"], ROOT / "gfd_v3" / row["name"])
        print(f"gfd {number}/{len(rows)} {row['name']}", flush=True)
    # one degree tiles from the integer degree below the box edge, plus one tile of margin for upstream area
    lats = range(int(LAOS_BOX[1]) - 1, int(LAOS_BOX[3]) + 1)
    lons = range(int(LAOS_BOX[0]) - 1, int(LAOS_BOX[2]) + 1)
    for lat in lats:
        for lon in lons:
            n, e = f"N{lat:02d}", f"E{lon:03d}"
            fetch(COP.format(n=n, e=e), ROOT / "cop30" / f"{n}{e}.tif", optional=True)
        print("cop30 row", lat, flush=True)


if __name__ == "__main__":
    main()
