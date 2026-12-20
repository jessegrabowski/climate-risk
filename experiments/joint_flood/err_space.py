"""Which part of the simulator's event-size field the model's error space cannot hold (16 Dec 2026, coordinator). Set 27, simulated only, no sampling.

True error per seen district = log of its look-weighted average event size (as in shift_check.py). Projected onto the model's error columns (shared_error, per
landmass block). The residual is then described by (a) the district's number of looks: a per-look part the model leaves to the count spread kappa shrinks like
1/sqrt(looks); (b) the correlation of residuals between districts 0-30 km and 100-300 km apart: a shared part the field misses shows up as correlated residuals."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

import model_final as mf
import simulate as sim

mf.WT_CAP = 0.85
g = sim.geometry()
t, d, tr = sim.simulate(g, 27)
n, e_d = len(g["c"]), g["ev_d"]
seen = np.flatnonzero(g["n_obs"] >= 1)
back = np.full(n, -1)
back[seen] = np.arange(len(seen))
ev = back[e_d]
A, evar, wt, info = mf.shared_error(g, d["K_ev"])
lw = mf.LAST_M1 / (1 + mf.LAST_M1 * info["single"])
lw = lw / np.bincount(e_d, lw, n)[e_d]
err = np.log(np.maximum(np.bincount(ev, lw * tr["size_look"], len(seen)), 1e-12))
res = np.full(len(seen), np.nan)
for i, a in A:
    if a.shape[1]:
        e1, *_ = np.linalg.lstsq(a, err[i] + 0.5 * evar[i], rcond=None)
        res[i] = err[i] + 0.5 * evar[i] - a @ e1
ok = np.isfinite(res)
nl = np.bincount(ev, minlength=len(seen))
print(f"true error SD {err[ok].std():.3f}, residual SD {res[ok].std():.3f}, residual share of variance {res[ok].var() / err[ok].var():.2f}; "
      f"residual |max| {np.abs(res[ok]).max():.2f}, 99% {np.quantile(np.abs(res[ok]), .99):.2f}", flush=True)
edges = [1, 2, 3, 5, 10, 20, 1000]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = ok & (nl >= lo) & (nl < hi)
    if m.sum() > 20:
        print(f"  looks {lo}-{hi - 1}: n {m.sum()}, residual SD {res[m].std():.3f}, x sqrt(looks) {np.sqrt((res[m]**2 * nl[m]).mean()):.3f}", flush=True)
lon, lat = g["lon"][seen], g["lat"][seen]
idx = np.flatnonzero(ok)
rng = np.random.default_rng(0)
a, b = rng.choice(idx, 400000), rng.choice(idx, 400000)
same_unit = g["unit"][seen][a] == g["unit"][seen][b]
km = mf.km_apart(lon, lat, a, b)
for lo, hi in ((0, 30), (30, 100), (100, 300), (300, 1000)):
    m = same_unit & (km >= lo) & (km < hi) & (a != b)
    if m.sum() > 50:
        print(f"  pairs {lo}-{hi} km (same block): n {m.sum()}, residual correlation {np.corrcoef(res[a[m]], res[b[m]])[0, 1]:+.3f}, true-error correlation {np.corrcoef(err[a[m]], err[b[m]])[0, 1]:+.3f}", flush=True)
print("calibration:", {k: info[k] for k in ("shared", "single", "reach_km", "error_sd")}, "simulator EVENT_PARTS[27]:", sim.EVENT_PARTS[27], flush=True)
