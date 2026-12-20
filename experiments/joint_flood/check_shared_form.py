"""Is the model's FORM of the landmass-wide satellite error right when its size is known exactly? Many redraws, no measurement, no fit. Usage: check_shared_form.py CASE REPS [extra cases]
The model takes the log of a landmass's average event size as normal, mean -v/2, variance v (v from the exact covariance of looks). Real event sizes are gamma-shaped and few, so the true
error may be wider or skewed. Standard errors treat a redraw as the unit."""
import json
import sys
import time

from pathlib import Path

import numpy as np

from scipy.stats import gamma, norm

sys.path.insert(0, "experiments/joint_flood")
import shared_calib as sc
import simulate as sm

# single-look spread; normal-score parts (share of variance, reach in km)
CASES = {"mild": (5.33, ((0.558, 300.0),)), "set25": (5.33, ((0.709, 900.0), (0.204, 25.0))), "above": (7.5, ((0.80, 1000.0), (0.14, 25.0)))}
for a in sys.argv[3:]:  # extra case given on the command line: name single share1 reach1 share2 reach2
    n_, s_, a1, r1, a2, r2 = a.split(",")
    CASES[n_] = (float(s_), ((float(a1), float(r1)), (float(a2), float(r2))))
case, reps = sys.argv[1], int(sys.argv[2])
single, parts = CASES[case]
g = sm.geometry()
t, d, tr = sm.simulate(g, 25)
lk = sc.Looks(g)
e_d, N, n = lk.e_d, lk.N, lk.n
seen = np.flatnonzero(g["n_obs"] >= 1)
land = g["unit"][seen]
x, w = np.polynomial.hermite_e.hermegauss(120)
w = w / w.sum()
f = lambda z: gamma.ppf(norm.cdf(z).clip(1e-12, 1 - 1e-12), 1 / single, scale=single)  # noqa: E731
r = np.linspace(0, 1, 101)
cov = np.array([(w[:, None] * w * f(x)[:, None] * f(a * x[:, None] + np.sqrt(1 - a * a) * x)).sum() - 1 for a in r])
exact = lambda km: np.interp(sum(p * np.exp(-0.5 * (km / R) ** 2) for p, R in parts), r, cov)  # noqa: E731
at0 = float(exact(np.zeros(1))[0])
lands = []
for u in np.unique(land):
    i = seen[land == u]
    if len(i) >= 30:
        a, b = np.meshgrid(i, i, indexing="ij")
        pos = np.full(n, -1)
        pos[i] = np.arange(len(i))
        at = np.flatnonzero(pos[e_d] >= 0)
        evs, ei = np.unique(lk.E[at], return_inverse=True)
        lands.append((i, sc.km_apart(g["lon"], g["lat"], a, b), at, pos[e_d[at]], ei, len(evs)))
m1 = np.maximum(N * tr["share"][e_d], 1e-3)
lw = m1 / (1 + m1 * single)
lw = lw / np.bincount(e_d, lw, n)[e_d]
BB = []
for i, km, at, di, ei, m in lands:
    B = np.zeros((len(i), m))
    B[di, ei] = lw[at]
    BB.append(B @ B.T)
cnt, TR = np.zeros(len(sc.MID)), np.zeros(len(sc.MID))
for j, (a, b, h) in zip(lk.groups, lk.pairs, strict=True):
    cnt += np.bincount(h, minlength=len(cnt))
    TR += np.bincount(h, exact(sc.km_apart(g["lon"], g["lat"], e_d[j][a], e_d[j][b])), len(cnt))
TR /= cnt
BY = []

rng, t0 = np.random.default_rng(int(sum(map(ord, case)))), time.time()
V = np.array([float((B2 * exact(km)).mean()) for (i, km, *_), B2 in zip(lands, BB, strict=True)])
E = np.zeros((reps, len(lands)))
for rep in range(reps):
    s = np.sqrt(1 - sum(a for a, _ in parts)) * rng.normal(size=len(e_d))
    for j, km in zip(lk.groups, lk.km, strict=True):
        for a, reach in parts:
            s[j] += np.sqrt(a * 2 / 100) * np.cos(km @ (rng.normal(size=(2, 100)) / reach) + rng.uniform(0, 2 * np.pi, 100)).sum(1)
    av = np.bincount(e_d, lw * f(s), n)
    E[rep] = [np.log(av[i].mean()) for i, *_ in lands]
Z = (E + 0.5 * V) / np.sqrt(V)
se = lambda q: q.mean(1).std() / np.sqrt(reps)  # noqa: E731
print(f"{case}: TRUE size {at0:.2f}, single {single}, {reps} redraws, {time.time() - t0:.0f} s")
print(f"  error / predicted SD: SD {Z.std():.2f}, root mean square {np.sqrt((Z**2).mean()):.2f}; within 1.6 {(np.abs(Z) < 1.6).mean():.3f} (se {se(np.abs(Z) < 1.6):.3f}); below -1.6 {(Z < -1.6).mean():.3f}; above 1.6 {(Z > 1.6).mean():.3f}")
for k, (i, *_, m) in enumerate(lands):
    print(f"    {g['isos'][g['c'][i[0]]]} districts {len(i):4d} events {m:3d}: predicted SD {np.sqrt(V[k]):.2f} actual SD {E[:, k].std():.2f}; mean predicted {-V[k] / 2:+.2f} actual {E[:, k].mean():+.2f}; within {(np.abs(Z[:, k]) < 1.6).mean():.2f}; skew {((E[:, k] - E[:, k].mean()) ** 3).mean() / E[:, k].std() ** 3:+.2f}", flush=True)
np.savez(f"results/2026-12-13-joint-flood/sim/tests/form_{case}.npz", E=E, V=V)
