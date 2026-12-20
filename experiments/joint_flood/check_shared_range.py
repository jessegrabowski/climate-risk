"""Does the calibrated shared error (shared_calib.py) give the right size, and the right error of whole landmasses, over a range of true sizes? Simulated events on the real footprints, no fit.
Usage: check_shared_range.py CASE REPS, CASE = name in CASES. True covariance is exact (Hermite series), not an average over redraws: that average scatters by a third and misled the first check.
Per redraw: measured and corrected size; landmass error (log of the average event size behind the landmass average) / SD predicted with the plain, the corrected and the exact covariance."""
import json
import os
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
ROUNDS, REPS_IN = (int(v) for v in os.environ.get("CALIB", "3,6").split(","))  # the model uses 4,12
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
rng, rows, Z, t0 = np.random.default_rng(321), [], [], time.time()
for rep in range(reps):
    s = np.sqrt(1 - sum(a for a, _ in parts)) * rng.normal(size=len(e_d))
    for j, km in zip(lk.groups, lk.km, strict=True):
        for a, reach in parts:
            s[j] += np.sqrt(a * 2 / 300) * np.cos(km @ (rng.normal(size=(2, 300)) / reach) + rng.uniform(0, 2 * np.pi, 300)).sum(1)
    size = f(s)
    K = np.minimum(rng.poisson(N * tr["share"][e_d] * size), N.astype(int)).astype(float)
    plain = sc.nnls(sc.BELL, np.maximum(lk.measure(K)[0], 0))[0]
    amp, one, log_sd, info = sc.calibrate(g, K, rounds=ROUNDS, reps=REPS_IN, seed=1000 + rep)
    BY.append(sc.BELL @ amp)
    reach = lambda v: np.sqrt((v * sc.KM_REACH**2).sum() / v.sum())  # noqa: E731
    rows.append([plain.sum(), amp.sum(), reach(plain), reach(amp), info["measured_single"], one, amp.sum() / one, log_sd])
    av = np.bincount(e_d, lw * size, n)
    for (i, km, *_), B2 in zip(lands, BB, strict=True):
        bell = np.exp(-0.5 * (km[:, :, None] / sc.KM_REACH) ** 2)
        v = [float((B2 * S).mean()) for S in (bell @ plain, bell @ amp, exact(km))]
        e = np.log(av[i].mean())
        Z.append([(e + 0.5 * q) / np.sqrt(q) for q in v])
    if rep % 5 == 4 or rep == reps - 1:
        R, z = np.array(rows), np.array(Z)
        m = R.mean(0)
        print(f"{case} after {rep + 1} redraws, {time.time() - t0:.0f} s. TRUE size {at0:.2f}, single {single}, share {at0 / single:.2f}")
        print(f"  size measured {m[0]:.2f} corrected {m[1]:.2f} (SD {R[:, 1].std():.2f}); reach measured {m[2]:.0f} corrected {m[3]:.0f}; single measured {m[4]:.2f} corrected {m[5]:.2f}; corrected share {m[6]:.2f}, at the 95% cap in {(R[:, 6] > 0.949).sum()}")
        print("  by distance: exact", TR.round(2).tolist(), "corrected", np.mean(BY, 0).round(2).tolist())
        print(f"  log(corrected/true): mean {np.log(R[:, 1] / at0).mean():+.2f} SD {np.log(R[:, 1] / at0).std():.2f}; SD stated by the calibration {m[7]:.2f}")
        for k, nm in enumerate(("measured", "corrected", "exact")):
            print(f"  landmass error / SD predicted with the {nm} covariance: SD {z[:, k].std():.2f}, within 1.6 {(np.abs(z[:, k]) < 1.6).mean():.2f}, below {(z[:, k] < -1.6).mean():.2f}, above {(z[:, k] > 1.6).mean():.2f}", flush=True)
Path(f"results/2026-12-13-joint-flood/sim/tests/range_{case}_{ROUNDS}_{REPS_IN}.json").write_text(json.dumps(dict(case=case, true=at0, single=single, rows=np.array(rows).tolist(), z=np.array(Z).tolist())))
