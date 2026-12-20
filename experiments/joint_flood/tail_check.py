"""Tail of the per-look flood size in the REAL satellite counts, against simulated sets (allowed by the coordinator, 15 Dec 2026, for setting the simulated range only).
Reads only flooded pixel counts per district and footprint, as sat_summaries.py does. No EM-DAT, no DesInventar, no model fit; the real counts are not saved;
the guard in prep_records.py is unchanged and stays closed.

Statistic (the same for real and simulated counts): for each district with at least MIN_LOOKS looks of at least MIN_PIX pixels and some flooding,
r = K / (n * m), where m is the district's flooded share over all its looks. r has mean 1 within a district; its tail shows how heavy the per-look size is
(Poisson noise is small at MIN_PIX pixels). Reported: share of r = 0, quantiles, the share of all flooded pixels in each district's largest look,
and log(q99 / q90) of r, which is larger for heavier tails.
Usage: pixi run python -I experiments/joint_flood/tail_check.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "experiments/joint_flood")
sys.path.insert(0, "experiments/gp_part2")
import prep_units as pu
import simulate as sim

MIN_LOOKS, MIN_PIX = 5, 200
SETS = (21, 22, 23, 24, 25, 27)


def tail(e_d, n, K):
    ok = n >= MIN_PIX
    d, nn, kk = e_d[ok], n[ok].astype(float), K[ok].astype(float)
    cnt = np.bincount(d, minlength=e_d.max() + 1)
    m = np.bincount(d, kk, len(cnt)) / np.maximum(np.bincount(d, nn, len(cnt)), 1)
    keep = (cnt[d] >= MIN_LOOKS) & (m[d] > 0)
    r = kk[keep] / (nn[keep] * m[d[keep]])
    dd = d[keep]
    big = np.zeros(len(cnt))
    np.maximum.at(big, dd, kk[keep])
    tot = np.bincount(dd, kk[keep], len(cnt))
    used = np.unique(dd)
    q = np.quantile(r, [0.5, 0.9, 0.99, 0.999])
    return dict(looks=int(keep.sum()), districts=len(used), zero=round(float((r == 0).mean()), 3), sd=round(float(r.std()), 2),
                q50=round(float(q[0]), 3), q90=round(float(q[1]), 2), q99=round(float(q[2]), 2), q999=round(float(q[3]), 2),
                log_q99_q90=round(float(np.log(q[2] / q[1])), 3), largest_look_share=round(float(np.median(big[used] / tot[used])), 3))


g = sim.geometry()
local = np.load("data/processed/gp_part2/units.npz")["local"]
K = np.full(len(g["ev_d"]), -1.0)
for u, (_, stem) in enumerate(pu.UNITS.values()):
    j = np.flatnonzero(g["ev_e"] // 1000 == u)
    if len(j):
        f = pu.OUT / f"abs2_tables_{stem}_gsw.npz"
        t = np.load(f if f.exists() else pu.OUT / f"abs2_tables_{stem}.npz")
        K[j] = t["flo_e"].sum(2)[g["ev_e"][j] % 1000, local[g["row"][g["ev_d"][j]]]]
assert (K >= 0).all() and (K <= g["ev_n"]).all()
out = {"real": tail(g["ev_d"], g["ev_n"], K)}
del K
for i in SETS:
    tr, d, _ = sim.simulate(g, i)
    out[f"set {i}"] = tail(g["ev_d"], g["ev_n"], d["K_ev"]) | dict(kappa=round(tr["kappa"], 3))
    print(i, out[f"set {i}"], flush=True)
Path("results/2026-12-13-joint-flood/tail_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
