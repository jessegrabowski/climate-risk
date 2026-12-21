"""
Grid boxes for the other countries of the Country Disaster Outlook (21 Dec 2026). India does not fit into memory as one grid, so its districts are split into
four blocks (north-west, north-east, south-west, south-east); a block's box covers its districts completely, so no district is cut. The split is only a
matter of memory: no setting differs between blocks. Usage: ``pixi run python -I experiments/fine_flood/outlook_blocks.py``
"""

import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk.data.gadm import load_units_in_country

BOXES = Path("data/processed/fine_flood/country_boxes.json")


def main() -> None:
    boxes = json.loads(BOXES.read_text())
    for iso in ("PAK", "TCD", "BFA", "BDI"):
        boxes[iso] = [round(float(v), 4) for v in load_units_in_country(iso, 2, c.CACHE).total_bounds]
    d = load_units_in_country("IND", 2, c.CACHE).reset_index(drop=True)
    pts = d.geometry.representative_point()
    label = np.where(pts.y >= 21.5, 0, 2) + np.where(pts.x >= 80.5, 1, 0)
    pd.DataFrame(dict(gid=d["gid"], unit=[f"IND_U{k}" for k in label])).to_csv(
        c.RESULTS / "auto_units_IND.csv", index=False
    )
    for k in range(4):
        boxes[f"IND_U{k}"] = [round(float(v), 4) for v in d.geometry[label == k].total_bounds]
        print(k, "districts", int((label == k).sum()))
    BOXES.write_text(json.dumps(boxes))
    for unit in ("PAK", "TCD", "BFA", "BDI", *[f"IND_U{k}" for k in range(4)]):
        w, s, e, n = boxes[unit]
        cells = (e - w + 0.4) * (n - s + 0.4) * 1200**2
        print(unit, boxes[unit], f"memory GB at 3 arcsec {cells * 40e-9:.1f}, at 6 {cells * 10e-9:.1f}")


if __name__ == "__main__":
    main()
