"""Is the shared satellite error of model_wide.py large enough for the real-like sets? Simulated data only, no fit. Usage: check_shared_real.py SET REPS
Event sizes of a set are drawn again many times with the set's own recipe. Each time: (1) measured size of the shared part and spread of single looks against the truth;
(2) per landmass, the true error of the landmass average (log of the average event size behind it) divided by the SD that the model predicts for it. If the model is right,
that ratio has SD 1 and lies within +-1.6 in 89% of cases. This is the part of the error that moves whole countries together."""
import sys
import time

import numpy as np

from scipy.stats import gamma, norm

sys.path.insert(0, "experiments/joint_flood")
import model_wide as mw
import simulate as sm

s, reps = int(sys.argv[1]), int(sys.argv[2])
g = sm.geometry()
t, d, tr = sm.simulate(g, s)
e_d, E, N, n = g["ev_d"], g["ev_e"], g["ev_n"], len(g["c"])
seen = np.flatnonzero(g["n_obs"] >= 1)
land = g["unit"][seen]
units = np.unique(land)
rng = np.random.default_rng(77)
groups = [np.flatnonzero(E == e) for e in np.unique(E)]
kms = []
for j in groups:
    lo, la = g["lon"][e_d[j]], g["lat"][e_d[j]]
    kms.append(111.2 * np.column_stack([lo * np.cos(np.deg2rad(la.mean())), la]))
parts = sm.EVENT_PARTS[s]


def sizes():
    x = np.sqrt(1 - sum(a for a, _ in parts)) * rng.normal(size=len(e_d))
    for j, km in zip(groups, kms, strict=True):
        for a, reach in parts:
            x[j] += np.sqrt(a * 2 / 300) * np.cos(km @ (rng.normal(size=(2, 300)) / reach) + rng.uniform(0, 2 * np.pi, 300)).sum(1)
    return gamma.ppf(norm.cdf(x).clip(1e-12, 1 - 1e-12), t["kappa"], scale=1 / t["kappa"])


true = np.zeros((2, len(mw.KM_EDGES) - 1))
rows, Z, sd, big, t0 = [], [], [], [], time.time()
for rep in range(reps):
    x = sizes()
    for j in groups:
        a, b = np.triu_indices(len(j), 1)
        h = np.digitize(mw.km_apart(g["lon"][e_d[j]], g["lat"][e_d[j]], a, b), mw.KM_EDGES) - 1
        u = h < true.shape[1]
        true += np.bincount(h[u], ((x[j][a] - 1) * (x[j][b] - 1))[u], true.shape[1]), np.bincount(h[u], minlength=true.shape[1])
    K = np.minimum(rng.poisson(N * tr["share"][e_d] * x), N.astype(int))
    A, var, wt, out = mw.shared_error(g, K)
    rows.append([out["shared"], out["single"], *out["by_km"]])
    m1 = np.maximum(N * tr["share"][e_d], 1e-3)
    lw = m1 / (1 + m1 * out["single"])
    av = (np.bincount(e_d, lw * x, n) / np.maximum(np.bincount(e_d, lw, n), 1e-12))[seen]
    for (i, a), u in zip(A, units, strict=True):
        if len(i) < 30:
            continue
        v = float((a.mean(0) ** 2).sum())
        Z.append((np.log(av[i].mean()) + 0.5 * v) / np.sqrt(v))
        sd.append((u, np.sqrt(v), np.log(av[i].mean())))
    if rep % 10 == 9:
        print("  done", rep + 1, "seconds", round(time.time() - t0), flush=True)
R, Z, sd = np.array(rows), np.array(Z), np.array(sd)
print(f"set {s}: shared size, measured mean {R[:, 0].mean():.2f} (89% {np.quantile(R[:, 0], 0.055):.2f} to {np.quantile(R[:, 0], 0.945):.2f}); single looks measured {R[:, 1].mean():.2f} true {1 / t['kappa']:.2f}")
print("  shared part by distance: true", (true[0] / true[1]).round(2).tolist(), "\n                        measured", R[:, 2:].mean(0).round(2).tolist())
print(f"  landmass error / predicted SD: mean {Z.mean():.2f}, SD {Z.std():.2f} (1 wanted), within 1.6: {(np.abs(Z) < 1.6).mean():.2f} (0.89 wanted), below -1.6: {(Z < -1.6).mean():.2f}, above 1.6: {(Z > 1.6).mean():.2f}, n {len(Z)}")
for u in np.unique(sd[:, 0]):
    k = sd[:, 0] == u
    print(f"    landmass {int(u)}: predicted SD {sd[k, 1].mean():.2f}, actual SD {sd[k, 2].std():.2f}, actual mean {sd[k, 2].mean():+.2f}, districts {(land == u).sum()}")
