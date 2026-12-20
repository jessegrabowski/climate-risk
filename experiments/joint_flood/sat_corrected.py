"""Corrected size and reach of the REAL shared satellite error (allowed by the coordinator, 15 Dec 2026, for this one purpose). Reads only flooded pixel counts per district and footprint,
as sat_summaries.py does. No EM-DAT, no DesInventar, no model fit; the counts are not saved; the guard in prep_records.py is unchanged and stays closed.
Usage: pixi run python -I experiments/joint_flood/sat_corrected.py"""
import json
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, "experiments/joint_flood")
sys.path.insert(0, "experiments/gp_part2")
import prep_units as pu
import shared_calib as sc

g = dict(np.load("data/processed/joint_flood/geometry_sea.npz"))
local = np.load("data/processed/gp_part2/units.npz")["local"]
g["c"] = np.unique(g["iso"], return_inverse=True)[1]
K = np.full(len(g["ev_d"]), -1.0)
for u, (_, stem) in enumerate(pu.UNITS.values()):
    j = np.flatnonzero(g["ev_e"] // 1000 == u)
    if len(j):
        f = pu.OUT / f"abs2_tables_{stem}_gsw.npz"
        t = np.load(f if f.exists() else pu.OUT / f"abs2_tables_{stem}.npz")
        K[j] = t["flo_e"].sum(2)[g["ev_e"][j] % 1000, local[g["row"][g["ev_d"][j]]]]
assert (K >= 0).all() and (K <= g["ev_n"]).all()
amp, single, log_sd, info = sc.calibrate(g, K)
out = dict(shared=round(float(amp.sum()), 2), parts={int(r): round(float(a), 2) for r, a in zip(sc.KM_REACH, amp, strict=True) if a > 0.005}, reach_km=round(float(np.sqrt((amp * sc.KM_REACH**2).sum() / amp.sum()))),
           single=round(single, 2), share_of_single=round(float(amp.sum() / single), 3), log_sd_of_size=round(log_sd, 3), **info)
Path("results/2026-12-13-joint-flood/sat_corrected.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
