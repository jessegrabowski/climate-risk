"""
Step A of the fine-flood test (task 8 Dec b): how many Global Flood Database events flood pixels in Laos, and how many
EM-DAT Laos floods 2000-2018 have a matching footprint.

A footprint counts as a Laos event when it flags at least MIN_PIXELS flooded, non-permanent-water pixels inside the country.
It matches an EM-DAT flood when its dates overlap the EM-DAT dates (widened by MARGIN_DAYS each side; the strict rule
uses none) and at least MIN_PIXELS of those pixels lie inside the GADM units EM-DAT lists for the flood. Floods listing no
unit cannot be matched by place and are counted separately.

Usage: ``pixi run python experiments/fine_flood/coverage.py``
Output: results/2026-12-08-fine-flood/{gfd_laos_events,coverage_matches}.csv and coverage.md
"""

import sys

from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

MIN_PIXELS = 10
MARGIN_DAYS = 14


def main() -> None:
    adm1, adm2 = c.laos_units(1), c.laos_units(2)
    country = adm1.geometry.union_all()
    geometry = {**dict(zip(adm1["gid"], adm1.geometry)), **dict(zip(adm2["gid"], adm2.geometry))}
    gfd = []
    flooded_in_units = {}
    emdat = c.emdat_laos_floods()
    for event in c.gfd_events():
        cut = c.read_laos(event["path"])
        if cut is None:
            continue
        inside = c.mask_of([country], cut["transform"], cut["shape"])
        flooded = (cut["bands"]["flooded"] > 0) & (cut["bands"]["jrc_perm_water"] == 0) & inside
        gfd.append(dict(dfo=event["dfo"], start=event["start"], end=event["end"], flooded_pixels=int(flooded.sum())))
        if flooded.sum() < MIN_PIXELS:
            continue
        per_unit = {}
        for row in emdat.iter_rows(named=True):
            gids = [g for g in (row["gid"] or []) if g in geometry]
            if gids:
                unit_mask = c.mask_of([geometry[g] for g in gids], cut["transform"], cut["shape"])
                per_unit[row["disno"]] = int((flooded & unit_mask).sum())
        flooded_in_units[event["dfo"]] = per_unit
    table = pl.DataFrame(gfd)
    laos = table.filter(pl.col("flooded_pixels") >= MIN_PIXELS)
    table.write_csv(c.RESULTS / "gfd_laos_events.csv")

    rows = []
    for row in emdat.iter_rows(named=True):
        matches = {}
        for margin in (0, MARGIN_DAYS):
            hit = [
                e
                for e in laos.iter_rows(named=True)
                if e["start"] <= row["end"] + timedelta(days=margin)
                and e["end"] >= row["start"] - timedelta(days=margin)
                and flooded_in_units.get(e["dfo"], {}).get(row["disno"], 0) >= MIN_PIXELS
            ]
            matches[margin] = [e["dfo"] for e in hit]
        rows.append(
            dict(
                disno=row["disno"],
                start=row["start"],
                end=row["end"],
                units_listed=len(row["gid"] or []),
                strict_matches=" ".join(map(str, matches[0])),
                margin_matches=" ".join(map(str, matches[MARGIN_DAYS])),
            )
        )
    result = pl.DataFrame(rows)
    result.write_csv(c.RESULTS / "coverage_matches.csv")
    placeable = result.filter(pl.col("units_listed") > 0)
    summary = (
        f"GFD files overlapping the Laos box: {table.height}; with >= {MIN_PIXELS} flooded pixels inside Laos: {laos.height}\n"
        f"EM-DAT Laos floods {c.YEARS[0]}-{c.YEARS[1]}: {result.height}; listing at least one unit: {placeable.height}\n"
        f"matched, strict dates: {placeable.filter(pl.col('strict_matches') != '').height} of {placeable.height}"
        f" ({placeable.filter(pl.col('strict_matches') != '').height / max(placeable.height, 1):.0%}); "
        f"of all {result.height}: {result.filter(pl.col('strict_matches') != '').height / max(result.height, 1):.0%}\n"
        f"matched, dates +-{MARGIN_DAYS} d: {placeable.filter(pl.col('margin_matches') != '').height} of {placeable.height}"
        f" ({placeable.filter(pl.col('margin_matches') != '').height / max(placeable.height, 1):.0%}); "
        f"of all {result.height}: {result.filter(pl.col('margin_matches') != '').height / max(result.height, 1):.0%}\n"
    )
    (c.RESULTS / "coverage.md").write_text(summary)
    print(summary)
    print(np.sort(laos["flooded_pixels"].to_numpy())[::-1][:15])


if __name__ == "__main__":
    main()
