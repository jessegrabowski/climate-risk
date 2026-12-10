"""
Download the Global Flood Database v3 footprints whose box touches Cambodia, Vietnam or Thailand (Laos' are already local) for
the link test (task 8 Dec e). Public anonymous bucket, ~0.6 GB, existing files skipped.
Usage: ``pixi run python experiments/fine_flood/link_download.py``
"""

import json
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download as d

BOXES = {"KHM": (102.3, 10.4, 107.7, 14.7), "VNM": (102.1, 8.5, 109.5, 23.4), "THA": (97.3, 5.6, 105.7, 20.5)}


def touches(b, box):
    return not (b[2] <= box[0] or b[0] >= box[2] or b[3] <= box[1] or b[1] >= box[3])


def main() -> None:
    rows = [
        r
        for r in json.loads(d.BOUNDS.read_text())
        if "bounds" in r and any(touches(r["bounds"], b) for b in BOXES.values())
    ]
    todo = [r for r in rows if not (d.ROOT / "gfd_v3" / r["name"]).exists()]
    print(
        len(rows),
        "footprints touch the three countries;",
        len(todo),
        "to fetch,",
        round(sum(r["size"] for r in todo) / 1e9, 2),
        "GB",
        flush=True,
    )
    for i, r in enumerate(todo, 1):
        d.fetch(d.GFD_URL + r["name"], d.ROOT / "gfd_v3" / r["name"])
        print(i, len(todo), r["name"], flush=True)


if __name__ == "__main__":
    main()
