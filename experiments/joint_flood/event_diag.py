"""Why the per-event effect failed on simulated set 21, and whether one satellite error field per landmass could replace it. No fits, simulated data only.
A: a district whose event sizes are gamma(0.37) (mean 1) is described by log-normal(s) x gamma(k) with mean m, the event model's form: which m fits best?
B: shared size error between districts of one event, by distance, estimated from event residuals only (no true values); compared with the truth put in.
C: size of the resulting error in a district's average, and how it compares with the actual error of the satellite share."""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.stats import gamma
sys.path.insert(0, "experiments/joint_flood")
import simulate as sim

rng = np.random.default_rng(1)
# A: large-count limit, so sizes are seen directly; mixture likelihood by Gauss-Hermite
x = np.maximum(rng.gamma(0.37, 1 / 0.37, 20000), 1e-4)
z, w = np.polynomial.hermite_e.hermegauss(60)
w = w / w.sum()
def nll(p, s):
    m, k = np.exp(p)
    mu = m * np.exp(s * z - s * s / 2)
    return -np.log((w * gamma.pdf(x[:, None], k, scale=mu / k)).sum(1) + 1e-300).sum()
print("A  s, fitted log mean (true 0), k, nll")
for s in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
    r = minimize(nll, [0.0, -0.5], args=(s,), method="Nelder-Mead")
    print(f"   {s:.1f}  {r.x[0]:+.2f}  {np.exp(r.x[1]):.2f}  {r.fun:.0f}", flush=True)

g = sim.geometry()
edges = np.array([0, 25, 50, 100, 200, 300, 500, 800, 1500])
def shared(g, d):
    """Average product of relative event residuals for pairs of districts seen by the same event, by distance."""
    n = len(g["c"]); e_d, K, N = g["ev_d"], d["K_ev"].astype(float), g["ev_n"].astype(float)
    Kt, Nt = np.bincount(e_d, K, n), np.bincount(e_d, N, n)
    ok = Kt[e_d] >= 20
    r = np.where(ok, K / np.maximum(N * (Kt / np.maximum(Nt, 1))[e_d], 1e-12) - 1, 0)
    num, den = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for ev in np.unique(g["ev_e"]):
        j = np.flatnonzero((g["ev_e"] == ev) & ok)
        if len(j) < 2: continue
        lo, la = g["lon"][e_d[j]], g["lat"][e_d[j]]
        a, b = np.triu_indices(len(j), 1)
        km = 111.2 * np.hypot((lo[a] - lo[b]) * np.cos(np.deg2rad((la[a] + la[b]) / 2)), la[a] - la[b])
        h = np.digitize(km, edges) - 1; u = h < len(num)
        num += np.bincount(h[u], (r[j][a] * r[j][b])[u], len(num)); den += np.bincount(h[u], minlength=len(num))
    return num / den
cnt = np.bincount(g["ev_e"].astype(int)); cnt = cnt[cnt > 0]
print("events", len(cnt), "districts per event quartiles", np.percentile(cnt, [25, 50, 75, 100]), "looks", len(g["ev_d"]), "events per landmass", np.bincount(np.unique(g["ev_e"]) // 1000))
print("B  shared relative variance by distance, km bins", edges.tolist())
for i in (0, 7, 12, 16, 18, 20, 21):
    t, d, tr = sim.simulate(g, i)
    print("  set", i, t["pattern"], np.round(shared(g, d), 2).tolist(), "kappa", round(t["kappa"], 2), flush=True)
