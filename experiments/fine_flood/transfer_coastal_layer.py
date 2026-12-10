"""
Does the Storms sea-connected low-lying-land layer add to terrain (HAND) in Vietnam's delta/coastal districts? (9 Dec 2026)

Rule fixed BEFORE scoring (coordinator message, Jan: "Yes, test it"):
* Layer: ``data/processed/coastal_surge/lecz_cells_levels.parquet`` (30 arcsecond cells, ~1 km; row = floor((90 - lat) * 120), col =
  floor((lon + 180) * 120), checked against the Vietnamese cell ranges). Each 250 m pixel takes its parent cell's value; pixels in
  no listed cell (not near the coast) take 0. Value = sea-connected land share at water level L (Copernicus GLO-90 heights, EGM2008).
* Primary level L = 2 m, fixed up front; 1 m and 5 m are pre-declared sensitivity runs. The term is the share, standardised.
* Rows: Vietnam delta/coastal districts only (``vnm_district_class.parquet``), the MODIS footprints of ``transfer_test.build``.
* Models (refitted on the group's own events, event and district intercepts): terrain only (log(1 + HAND)); terrain + coastal;
  coastal only. Placebo: the coastal share permuted at random over the group's pixels (a refit of terrain + coastal).
* Within-district AUC on held-out rows; two holdouts: 30% of events (8 splits) and 30% of 0.5 degree blocks (8 splits).
* Pass: mean AUC gain of terrain + coastal over terrain only at least 0.01 on both holdouts, and the placebo gain below 0.01.
Caveats: water levels are above the tide model's mean sea level and heights are EGM2008 (up to about 1 m apart, not corrected); no
flood defences; rows come from floods of any cause, not only coastal ones.
Usage (add ``--250m`` for the 250 m rebuild from ``coastal_levels_250m.py``; nothing else changes): ``systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 pixi run python experiments/fine_flood/transfer_coastal_layer.py``
Output: results/2026-12-08-fine-flood/coastal-layer-test.csv (per split) and coastal-layer-summary.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import model as m
import transfer_test as t

LAYER = Path("data/processed/coastal_surge/lecz_cells_levels.parquet")
LEVELS = {"coast1": "frac1", "coast2": "frac2", "coast5": "frac5"}
N_SPLITS = 8
SETS = {
    "terrain_only": ["hand"],
    "terrain_plus_coast2": ["hand", "coast2"],
    "coast2_only": ["coast2"],
    "terrain_plus_coast1": ["hand", "coast1"],
    "terrain_plus_coast5": ["hand", "coast5"],
}


RESOLUTION_250M = "--250m" in sys.argv  # the 250 m rebuild from the 90 m labels (same rule, same splits)
SUFFIX = "-250m" if RESOLUTION_250M else ""


def coastal_grids(shape, ox, oy, usable) -> dict:
    if RESOLUTION_250M:
        grids = np.load(t.OUT / "vnm_coast_levels_250m.npz")
        out = {name: grids[name].astype("float64") for name in LEVELS}
        print(
            "250 m pixels with any sea-connected land (usable)",
            round(float((out["coast2"][usable] > 0).mean()), 3),
            flush=True,
        )
        return out
    cells = pl.scan_parquet(LAYER).filter(pl.col("iso3") == "VNM").select("row", "col", *LEVELS.values()).collect()
    lat = oy - (np.arange(shape[0]) + 0.5) * c.STEP
    lon = ox + (np.arange(shape[1]) + 0.5) * c.STEP
    row = np.floor((90 - lat) * 120).astype(np.int64)[:, None] + np.zeros(shape, np.int64)
    col = np.floor((lon + 180) * 120).astype(np.int64)[None, :] + np.zeros(shape, np.int64)
    key = row.ravel() * 100_000 + col.ravel()
    cell_key = cells["row"].to_numpy() * 100_000 + cells["col"].to_numpy()
    order = np.argsort(cell_key)
    sorted_key = cell_key[order]
    pos = np.clip(np.searchsorted(sorted_key, key), 0, len(sorted_key) - 1)
    found = sorted_key[pos] == key
    out = {}
    for name, column in LEVELS.items():
        values = cells[column].to_numpy()[order][pos]
        out[name] = np.where(found, values, 0.0).reshape(shape)
    print("pixels in a listed cell", round(float(found.reshape(shape)[usable].mean()), 3), flush=True)
    return out


def main() -> None:
    rng = np.random.default_rng(t.SEED)
    rows, raw, stats, district, usable, n_events = t.build("VNM", rng)
    z = np.load(t.OUT / "vnm_terrain_250m.npz")
    ox, oy = z["origin"]
    raw.update(coastal_grids(raw["hand"].shape, ox, oy, usable))
    delta_numbers = (
        pl.read_parquet(t.OUT / "vnm_district_class.parquet").filter(pl.col("delta_coastal"))["n"].to_numpy()
    )
    mask = np.isin(rows["district"], delta_numbers)
    sub = {k: v[mask] for k, v in rows.items()}
    delta_pixels = usable & np.isin(district, delta_numbers)
    elevation = z["elevation_m"]
    for lev in ("coast2",):  # check on the datum/co-location: elevation by coastal share
        v, e = raw[lev][delta_pixels], elevation[delta_pixels]
        print(
            "median elevation (m) by share of 2 m sea-connected land: 0:",
            round(float(np.nanmedian(e[v == 0])), 1),
            " 0-0.5:",
            round(float(np.nanmedian(e[(v > 0) & (v <= 0.5)])), 1),
            " >0.5:",
            round(float(np.nanmedian(e[v > 0.5])), 1),
            flush=True,
        )
    stats = {k: (np.nanmean(v[delta_pixels]), np.nanstd(v[delta_pixels])) for k, v in raw.items()}
    flooded = {d: int(((sub["district"] == d) & (sub["y"] == 1)).sum()) for d in np.unique(sub["district"])}
    keep = [d for d, n in flooded.items() if n >= m.MIN_DISTRICT_ROWS]
    sub["group"] = np.where(np.isin(sub["district"], keep), sub["district"], -1)
    groups = sorted(set(sub["group"]))
    ny, nx = district.shape
    yy, xx = np.indices((ny, nx))
    block = (np.floor((yy * c.STEP) / 0.5) * 1000 + np.floor((xx * c.STEP) / 0.5)).astype(int)
    row_block = block.ravel()[sub["pixel"]]
    print("delta/coastal rows", len(sub["y"]), "flooded", int(sub["y"].sum()), "groups", len(groups), flush=True)
    permuted = np.where(delta_pixels, raw["coast2"], np.nan)
    records = []
    for kind in ("event", "block"):
        for split in range(N_SPLITS):
            if kind == "event":
                held = rng.random(n_events) < 0.3
                if held.sum() == 0 or held.all():
                    held[rng.integers(n_events)] = True
                test_mask = held[sub["event"]]
            else:
                blocks = np.unique(row_block)
                held_blocks = blocks[rng.random(len(blocks)) < 0.3]
                test_mask = np.isin(row_block, held_blocks)
            if test_mask.sum() == 0 or test_mask.all():
                continue
            train, test = m.subset(sub, ~test_mask, m.FIT_ROWS, rng), m.subset(sub, test_mask, 300_000, rng)
            shuffled = raw["coast2"].copy()
            idx = np.flatnonzero(delta_pixels.ravel())
            shuffled.flat[idx] = raw["coast2"].flat[rng.permutation(idx)]
            placebo = dict(raw, coast2=shuffled)
            rec = dict(holdout=kind, split=split)
            for name, names in SETS.items():
                b, _, _ = m.fit(train, raw, stats, names, groups, n_events)
                rec[name] = m.score_auc(test, raw, stats, names, b)[0]
            b, _, _ = m.fit(train, placebo, stats, SETS["terrain_plus_coast2"], groups, n_events)
            rec["placebo_terrain_plus_coast2"] = m.score_auc(test, placebo, stats, SETS["terrain_plus_coast2"], b)[0]
            records.append(rec)
            print(rec, flush=True)
    df = pl.DataFrame(records)
    df.write_csv(c.RESULTS / f"coastal-layer-test{SUFFIX}.csv")
    out = []
    for kind in ("event", "block"):
        d = df.filter(pl.col("holdout") == kind)
        base = d["terrain_only"].mean()
        out.append(
            dict(
                holdout=kind,
                splits=len(d),
                terrain_only=base,
                **{f"{n}": float(d[n].mean()) for n in [*SETS, "placebo_terrain_plus_coast2"] if n != "terrain_only"},
                gain_coast2=float((d["terrain_plus_coast2"] - d["terrain_only"]).mean()),
                gain_placebo=float((d["placebo_terrain_plus_coast2"] - d["terrain_only"]).mean()),
                gain_coast1=float((d["terrain_plus_coast1"] - d["terrain_only"]).mean()),
                gain_coast5=float((d["terrain_plus_coast5"] - d["terrain_only"]).mean()),
            )
        )
    pl.DataFrame(out).write_csv(c.RESULTS / f"coastal-layer-summary{SUFFIX}.csv")
    print(pl.DataFrame(out).to_pandas().round(4).T.to_string(), flush=True)


if __name__ == "__main__":
    main()
