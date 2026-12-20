"""Three descriptive summaries of the REAL satellite flood counts, before the Step 2 report (allowed by the coordinator, 14 Dec 2026): share of zero looks, spread of
single looks, size and reach of the error shared within an event. Reads only flooded pixel counts per district and footprint. No EM-DAT, no DesInventar, no model fit.
The counts are not saved. The guard in prep_records.py is unchanged and stays closed. Use: set simulated ranges and check priors, not choose between structures.
Usage: pixi run python -I experiments/joint_flood/sat_summaries.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "experiments/joint_flood")
sys.path.insert(0, "experiments/gp_part2")
import model_shared as ms
import prep_units as pu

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
out = dict(looks=len(K), zero_looks=round(float((K == 0).mean()), 3), zero_by_landmass={str(g["unit_names"][u]): round(float((K[g["ev_e"] // 1000 == u] == 0).mean()), 3) for u in np.unique(g["ev_e"] // 1000)})
from scipy.optimize import nnls  # the shared size at distance 0 before model_shared's cap of 80% of the single-look spread
by = np.array(ms.shared_error(g, K)[3]["by_km"])
mid = (ms.KM_EDGES[1:] + ms.KM_EDGES[:-1]) / 2
amp = nnls(np.exp(-0.5 * (mid[:, None] / ms.KM_REACH) ** 2), by)[0]
out["no_cap"] = dict(shared=round(float(amp.sum()), 2), parts={int(r): round(float(a), 2) for r, a in zip(ms.KM_REACH, amp) if a > 0.005})
for end in (None, "low", "high"):
    i = ms.shared_error(g, K, end=end)[3]
    out[end or "measured"] = {k: i[k] for k in ("shared", "single", "reach_km", "by_km", "error_sd")}
Path("results/2026-12-13-joint-flood/sat_summaries.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
