"""
Follow-up to low_ground_rule_test.py, chosen AFTER seeing its results (exploration): scrambled heights as a placebo, and a shared steepness
fitted without the country it is scored on. Usage: ``pixi run python -I experiments/fine_flood/low_ground_rule_explore.py``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import low_ground_rule_test as t

ISOS = ["MAR", "ESP", "EGY", "SDN", "LAO", "KHM", "VNM", "THA"]
rng = np.random.default_rng(t.SEED)
floods = {i: list(t.load(t.COUNTRIES[i], "obs_p", "flo_p").values()) for i in ISOS}


def scrambled(parts):
    out = []
    for obs, flo, xb in parts:
        order = rng.permuted(np.tile(np.arange(len(xb)), (len(obs), 1)), axis=1)
        out.append((np.take_along_axis(obs, order, 1), np.take_along_axis(flo, order, 1), xb))
    return out


rows = []
for iso in ISOS:
    others = [i for i in ISOS if i != iso]

    def loss(b, others=others):
        return -np.mean([np.mean([t.gain(p, b) for p in floods[i]]) for i in others])

    shared = minimize_scalar(loss, bounds=(-6, 0), method="bounded").x
    base = np.array([t.gain(p, t.BETA) for p in floods[iso]])
    steep = np.array([t.gain(p, shared) for p in floods[iso]])
    mean, lo, hi = t.interval(steep - base, rng)
    sham = np.mean([np.mean([t.gain(scrambled(p), t.BETA) for p in floods[iso]]) for _ in range(10)])
    rows.append(dict(iso=iso, floods=len(base), gain_now=base.mean(), smallest_flood=base.min(), scrambled=sham, shared_slope=shared, extra=mean, lo=lo, hi=hi))  # fmt: skip
table = pl.DataFrame(rows)
table.write_csv(t.RES / "low_ground_explore.csv")
with pl.Config(tbl_rows=20, tbl_cols=20, float_precision=3, tbl_width_chars=160):
    print(table)
