"""
Coastal and delta scores of the Laos terrain coefficients (9 Dec 2026; requested by the coordinator session).

Scores the Laos coefficients (no refit, so all events are test data) inside boxes: Mekong delta (VNM, lat 8.4-11.0, lon 104.5-107.0),
Chao Phraya plain with Bangkok (THA, lat 13.0-15.5, lon 99.8-101.5), Cambodian coast (KHM, lat 10.3-11.8, lon 102.3-104.5), and
the rest of each country. Within-district AUC on rows whose pixel lies in the box (districts cut by the box are scored on the part
inside it). Uses ``transfer_test.build``.
Usage: ``pixi run python experiments/fine_flood/transfer_coastal.py KHM VNM THA``  Output: results/.../transfer-coastal.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import model as m
import transfer_test as t

REGIONS = {
    "KHM": {"Cambodian coast": (10.3, 11.8, 102.3, 104.5)},
    "VNM": {"Mekong delta": (8.4, 11.0, 104.5, 107.0)},
    "THA": {"Chao Phraya plain (Bangkok)": (13.0, 15.5, 99.8, 101.5)},
}


def main(isos: list[str]) -> None:
    beta, stats_laos = t.laos_reference()
    out = []
    for iso in isos:
        rng = np.random.default_rng(t.SEED)
        rows, raw, stats, district, usable, n_events = t.build(iso, rng)
        z = np.load(t.OUT / f"{iso.lower()}_terrain_250m.npz")
        ox, oy = z["origin"]
        ncol = raw["hand"].shape[1]
        lat = oy - (rows["pixel"] // ncol + 0.5) * c.STEP
        lon = ox + (rows["pixel"] % ncol + 0.5) * c.STEP
        in_any = np.zeros(len(lat), bool)
        masks = {}
        for name, (la0, la1, lo0, lo1) in REGIONS[iso].items():
            masks[name] = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
            in_any |= masks[name]
        masks["rest of country"] = ~in_any
        masks["whole country"] = np.ones(len(lat), bool)
        for name, mask in masks.items():
            sub = m.subset(rows, mask, 400_000, rng)
            rec = dict(iso=iso, region=name, rows=int(mask.sum()), flooded=int(rows["y"][mask].sum()))
            for model_name, names in t.FEATURES.items():
                auc, _, n_d = m.score_auc(sub, raw, stats_laos, names, beta[model_name])
                rec[f"auc_{model_name}"], rec[f"districts_{model_name}"] = auc, n_d
            out.append(rec)
            print(rec, flush=True)
    pl.DataFrame(out).write_csv(c.RESULTS / "transfer-coastal.csv")


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
