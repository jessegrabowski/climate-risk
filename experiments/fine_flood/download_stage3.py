"""
Stage 3 downloads (Jan's yes, 10 Dec 2026): Global Flood Database v3 footprints and Copernicus DEM GLO-30 tiles for MMR, MYS, IDN, PHL, TLS.

* Footprints: the public bucket ``gfd_v3`` (anonymous, https://storage.googleapis.com/gfd_v3/), files whose bounding box overlaps one of the five
  countries' GADM bounds (plus 0.5 degrees) and that are not already in ``data/raw/fine_flood/gfd_v3``. Into a new folder ``gfd_v3_stage3``.
* DEM: open AWS bucket ``copernicus-dem-30m`` (no account), 1 degree tiles touching the countries (GADM simplified, widened 0.5 degrees), land
  tiles only (ocean tiles are absent from the bucket and skipped), not already in ``cop30`` or ``cop30_sea3``. Into a new folder ``cop30_stage3``.
Downloaded files are untrusted data: nothing is run from these folders. Resumable (curl continues partial files).
Licence of the DEM: (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the EU and ESA.

Usage: ``pixi run python experiments/fine_flood/download_stage3.py list [stage3|nafr|outlook]`` (writes lists, downloads nothing); ``... get`` downloads.
"""

import json
import subprocess
import sys

from pathlib import Path

import geopandas as gpd
import numpy as np

from shapely.geometry import box

ROOT = Path("data/raw/fine_flood")
RES = Path("results/2026-12-08-fine-flood")
STAGES = {
    "stage3": (["MMR", "MYS", "IDN", "PHL", "TLS"], "stage3"),
    "nafr": (
        ["MAR", "DZA", "TUN", "LBY", "EGY", "SDN", "ESP", "PRT"],
        "nafr",
    ),  # 10 Dec: North Africa and Iberia, folders gfd_v3_nafr and cop30_nafr
    "outlook": (
        ["IND", "PAK", "TCD", "BFA", "BDI"],
        "outlook",
    ),  # 21 Dec: other countries of the Country Disaster Outlook
}
ISOS, SUFFIX = STAGES[sys.argv[2] if len(sys.argv) > 2 else "stage3"]
MARGIN = 0.5
GFD_URL = "https://storage.googleapis.com/gfd_v3/"
COP = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{n}_00_{e}_00_DEM/Copernicus_DSM_COG_10_{n}_00_{e}_00_DEM.tif"


def shapes():
    layer = gpd.read_file(
        "data/gadm/gadm_410.gpkg",
        layer="gadm_410",
        columns=["GID_0"],
        where="GID_0 IN (" + ",".join(f"'{i}'" for i in ISOS) + ")",
    )
    return layer.groupby("GID_0").geometry.apply(lambda g: g.union_all()).simplify(0.01)


def tile_names(shape_by_iso) -> list[str]:
    names = set()
    for shape in shape_by_iso:
        x0, y0, x1, y1 = shape.buffer(MARGIN).bounds
        wide = shape.buffer(MARGIN)
        for lat in range(int(np.floor(y0)), int(np.ceil(y1))):
            for lon in range(int(np.floor(x0)), int(np.ceil(x1))):
                if wide.intersects(box(lon, lat, lon + 1, lat + 1)):
                    names.add(f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}")
    have = {
        p.stem
        for sub in ("cop30", "cop30_sea3", "cop30_stage3", "cop30_nafr", f"cop30_{SUFFIX}")
        for p in (ROOT / sub).glob("*.tif")
    }
    return sorted(n for n in names if n not in have)


def footprints(shape_by_iso) -> list[dict]:
    boxes = [shape.buffer(MARGIN).bounds for shape in shape_by_iso]
    have = {
        p.name
        for sub in ("gfd_v3", "gfd_v3_stage3", "gfd_v3_nafr", f"gfd_v3_{SUFFIX}")
        for p in (ROOT / sub).glob("*.tif")
    }
    out = []
    for f in json.loads((RES / "gfd_v3_bounds.json").read_text()):
        w, s, e, n = f["bounds"]
        if f["name"] not in have and any(w < bx[2] and e > bx[0] and s < bx[3] and n > bx[1] for bx in boxes):
            out.append(f)
    return out


def curl(url: str, target: Path, soft: bool = False) -> None:
    if target.exists():
        return
    part = target.with_name(target.name + ".part")
    done = subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "3", "-o", str(part), url])
    if done.returncode:
        part.unlink(missing_ok=True)  # a DEM tile with no land is not in the bucket (HTTP 404)
        if not soft or done.returncode != 22:  # 22: HTTP error such as 404; anything else is a real failure
            print("FAILED", url, flush=True)
        return
    part.rename(target)


def main(mode: str) -> None:
    sh = list(shapes())
    names, fps = tile_names(sh), footprints(sh)
    (RES / f"cop30_{SUFFIX}_candidates.txt").write_text("\n".join(names) + "\n")
    (RES / f"gfd_v3_{SUFFIX}_files.txt").write_text("\n".join(f["name"] for f in fps) + "\n")
    print(
        len(fps),
        "footprints, about",
        round(sum(f["size"] for f in fps) / 1e9, 2),
        "GB;",
        len(names),
        "candidate DEM tiles, at most about",
        round(len(names) * 0.043, 1),
        "GB",
        flush=True,
    )
    if mode != "get":
        return
    (ROOT / f"gfd_v3_{SUFFIX}").mkdir(parents=True, exist_ok=True)
    (ROOT / f"cop30_{SUFFIX}").mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(fps, 1):
        curl(GFD_URL + f["name"], ROOT / f"gfd_v3_{SUFFIX}" / f["name"])
        if i % 10 == 0:
            print(f"footprints {i}/{len(fps)}", flush=True)
    for i, n in enumerate(names, 1):
        curl(COP.format(n=n[:3], e=n[3:]), ROOT / f"cop30_{SUFFIX}" / f"{n}.tif", soft=True)
        if i % 25 == 0:
            print(f"tiles {i}/{len(names)}", flush=True)
    print(
        "EXIT done:",
        len(list((ROOT / f"gfd_v3_{SUFFIX}").glob("*.tif"))),
        "footprints,",
        len(list((ROOT / f"cop30_{SUFFIX}").glob("*.tif"))),
        "DEM tiles",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "list")
