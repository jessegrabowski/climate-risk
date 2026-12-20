"""Does the measured shared event error (size, reach) read low? Simulated data only. The true parameters and districts of a clustered set are kept and the event sizes
are drawn again many times. Truth = average of (true size - 1) x (true size - 1) over the same pairs of looks, over all redraws.
Two estimators: "old" = residuals from the district's own average, divided by (1 - 1/looks); "new" = also corrects for dividing by an ESTIMATED average:
1 + shared = sum of z z' within events / sum of z z' across different events, with z = look / district average. For gamma sizes this is exact for single looks."""
import sys
import time
import numpy as np
from scipy.optimize import nnls
from scipy.stats import gamma, norm
sys.path.insert(0, "experiments/joint_flood")
import model as jm
import model_shared as ms
import simulate as sm

R, REPS = ms.KM_REACH, int(sys.argv[2]) if len(sys.argv) > 2 else 40
s = int(sys.argv[1])
g = sm.geometry()
t, d, tr = sm.simulate(g, s)
e_d, E, N, n = g["ev_d"], g["ev_e"], g["ev_n"].astype(float), len(g["c"])
nl = np.bincount(e_d, minlength=n)
mid = (ms.KM_EDGES[1:] + ms.KM_EDGES[:-1]) / 2
G = np.exp(-0.5 * (mid[:, None] / R) ** 2)
nb = len(mid)
ev = []
for q in np.unique(E):
    j = np.flatnonzero(E == q)
    a, b = np.meshgrid(e_d[j], e_d[j], indexing="ij")
    h = (np.digitize(ms.km_apart(g["lon"], g["lat"], a, b), ms.KM_EDGES) - 1).astype(np.int8)
    h[np.tril_indices(len(j))] = nb
    phi, w2 = jm.basis(g["lon"][e_d[j]], g["lat"][e_d[j]])
    ev.append((j, h, phi * jm.spectral_weights(0.3, w2)))
rng = np.random.default_rng(99)


def sizes():
    x = np.zeros(len(e_d))
    for j, h, p in ev:
        x[j] = p @ rng.normal(size=p.shape[1]) if len(j) > 1 else 0
    x = np.sqrt(0.7) * x + np.sqrt(0.3) * rng.normal(size=len(x))
    return gamma.ppf(norm.cdf(x).clip(1e-9, 1 - 1e-9), t["kappa"], scale=1 / t["kappa"])


def bins(h, M):
    return np.bincount(h.ravel(), M.ravel(), nb + 1)[:nb]


def measure(K):
    Kt, Nt = np.bincount(e_d, K, n), np.bincount(e_d, N, n)
    ok = (Kt[e_d] >= 20) & (nl[e_d] >= 3)
    mu = N * (Kt / np.maximum(Nt, 1))[e_d]
    z = np.where(ok, K / np.maximum(mu, 1e-12), 0)
    o = np.zeros((len(ev), 4, nb))
    for q, (j, h, _) in enumerate(ev):
        k = np.flatnonzero(ok[j])
        if len(k) < 2:
            continue
        hh, zz, m = h[np.ix_(k, k)], z[j[k]], nl[e_d[j[k]]].astype(float)
        P, L = np.outer(zz, zz), np.sqrt(np.outer(m, m))
        o[q] = bins(hh, np.outer(zz - 1, zz - 1)), bins(hh, 1 - 1 / np.maximum.outer(m, m)), bins(hh, P), bins(hh, (L - P) / (L - 1))
    big = ok & (mu >= 20)
    m = nl[e_d[big]]
    z2 = z[big] ** 2 - 1 / mu[big]
    return o, ((z[big] - 1) ** 2 - 1 / mu[big]).sum() / (1 - 1 / m).sum(), z2.sum() / ((m - z2) / (m - 1)).sum() - 1


def curves(o):
    a = o.sum(0)
    return a[0] / np.maximum(a[1], 1), a[2] / np.maximum(a[3], 1) - 1


def size_reach(c):
    amp = nnls(G, c)[0]
    return amp.sum(), np.sqrt((amp * R**2).sum() / max(amp.sum(), 1e-12))


o, s_old, s_new = measure(d["K_ev"].astype(float))
print("set", s, "the simulated set itself: old", np.round(size_reach(curves(o)[0]), 2), "single", round(s_old, 2), "| new", np.round(size_reach(curves(o)[1]), 2), "single", round(s_new, 2), "| true single", round(1 / t["kappa"], 2), flush=True)
pick = np.random.default_rng(5).integers(0, len(o), (200, len(o)))
for k, nm in enumerate(("old", "new")):
    b = np.array([size_reach(curves(o[p])[k]) for p in pick])
    print("  redrawing events,", nm, "size 5.5/50/94.5%", np.quantile(b[:, 0], [0.055, 0.5, 0.945]).round(2), "reach", np.quantile(b[:, 1], [0.055, 0.5, 0.945]).round(0), "correlation", np.corrcoef(b.T)[0, 1].round(2), flush=True)
T, C, SR, inside, t0 = np.zeros((2, nb)), [], [], [], time.time()
for rep in range(REPS):
    x = sizes()
    for j, h, _ in ev:
        T[0] += bins(h, np.outer(x[j] - 1, x[j] - 1))
        T[1] += np.bincount(h.ravel(), minlength=nb + 1)[:nb]
    o, a, b = measure(np.minimum(rng.poisson(N * tr["share"][e_d] * x), N))
    c = curves(o)
    C.append(c)
    SR.append([*size_reach(c[0]), a, *size_reach(c[1]), b])
    if rep < 25:
        bt = np.array([size_reach(curves(o[p])[1]) for p in pick[:100]])
        inside.append(np.quantile(bt, [0.055, 0.945], axis=0))
true = T[0] / T[1]
ts = size_reach(true)
C, SR = np.array(C), np.array(SR)
print("  redraws", REPS, "seconds", round(time.time() - t0))
print("  shared part by distance: true", true.round(2).tolist(), "\n    old mean", C[:, 0].mean(0).round(2).tolist(), "\n    new mean", C[:, 1].mean(0).round(2).tolist())
print("  size, reach, single: true", round(ts[0], 2), round(ts[1]), round(1 / t["kappa"], 2), "| old mean", SR[:, :3].mean(0).round(2), "| new mean", SR[:, 3:].mean(0).round(2), "| new SD", SR[:, 3:].std(0).round(2))
I = np.array(inside)
print("  new estimator: redrawn 89% range holds the truth, size", ((I[:, 0, 0] <= ts[0]) & (ts[0] <= I[:, 1, 0])).mean().round(2), "reach", ((I[:, 0, 1] <= ts[1]) & (ts[1] <= I[:, 1, 1])).mean().round(2), "of", len(I), flush=True)
