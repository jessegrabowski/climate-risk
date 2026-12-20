"""model_recurtot before any fit. Modes, one process each:
op     conv_tot_op.py against the full sum (conv_op.conv_core) and, for a few cases, 40-digit arithmetic; its derivatives against finite differences in 40 digits.
model  set 29, five points: satellite part and its gradient of the built model against a separate numpy calculation; median prior against scipy; by district group."""

import sys

import numpy as np
from conv_op import conv_core
from conv_tot_op import tot_core

mode = sys.argv[1]
rng = np.random.default_rng(5)


def naive(K, me, mr, k):
    r = [conv_core(K[i : i + 1], me[i : i + 1], mr[i : i + 1], float(k[i])) for i in range(len(K))]
    return [np.array([x[q][0] for x in r]) for q in range(4)]


if mode == "op":
    n = 6000
    K = np.where(rng.random(n) < 0.2, 0, np.floor(np.exp(rng.uniform(0, np.log(60000), n)))).astype(float)
    me, mr, k = np.exp(rng.uniform(np.log(1e-3), np.log(1e5), n)), np.exp(rng.uniform(np.log(1e-8), np.log(1e5), n)), np.exp(rng.uniform(np.log(0.05), np.log(300), n))
    near = rng.random(n) < 0.7  # most cases with the total near its mean, as in the data
    me[near] = np.maximum(K[near], 0.3) * np.exp(rng.normal(0, 0.8, near.sum())) * rng.choice([1, 0.5, 0.05], near.sum())
    a, b = naive(K, me, mr, k), tot_core(K, me, mr, k)
    for nm, x, y in zip(("log P", "d mu_ev", "d mu_rec", "d k"), a, b):
        d = np.abs(x - y)
        print(f"{nm:9s} {n} cases, K to {K.max():.0f}: largest absolute difference {d.max():.2e}, largest relative {np.max(d / np.maximum(np.abs(x), 1e-6)):.2e}, worst case K {K[d.argmax()]:.0f} me {me[d.argmax()]:.3g} mr {mr[d.argmax()]:.3g} k {k[d.argmax()]:.3g}")
    try:
        import mpmath as mp
    except ImportError:
        sys.exit("mpmath not available")
    mp.mp.dps = 40

    def exact(K, a, b, k):
        a, b, k = mp.mpf(a), mp.mpf(b), mp.mpf(k)
        return mp.log(mp.fsum(mp.gamma(j + k) / mp.gamma(k) / mp.factorial(j) * (k / (k + a)) ** k * (a / (k + a)) ** j * mp.exp(-b) * b ** (K - j) / mp.factorial(K - j) for j in range(K + 1)))

    worst = [0.0] * 4
    for K_, a_, b_, k_ in [(0, 0.5, 1e-6, 0.2), (1, 0.01, 1e-9, 0.2), (3, 40, 2, 0.19), (12, 0.1, 11, 0.3), (60, 70, 1e-7, 1.3), (200, 15, 190, 0.6), (200, 300, 5, 40), (900, 1200, 400, 0.19), (900, 5, 900, 8)]:
        f, h = tot_core(*(np.array([float(x)]) for x in (K_, a_, b_, k_))), mp.mpf(10) ** -12
        ex = [exact(K_, a_, b_, k_)] + [(exact(K_, *(mp.mpf(v) * (1 + h * (q == w)) for w, v in enumerate((a_, b_, k_)))) - exact(K_, *(mp.mpf(v) * (1 - h * (q == w)) for w, v in enumerate((a_, b_, k_))))) / (2 * h * mp.mpf((a_, b_, k_)[q])) for q in range(3)]
        for q in range(4):
            worst[q] = max(worst[q], float(abs(mp.mpf(float(f[q][0])) - ex[q]) / max(abs(ex[q]), mp.mpf(10) ** -6)))
    print("against 40-digit arithmetic, 9 cases: largest relative difference log P %.1e, d mu_ev %.1e, d mu_rec %.1e, d k %.1e" % tuple(worst))
    sys.exit()

import time  # noqa: E402

import model_final as mf  # noqa: E402
import model_recurtot as mm  # noqa: E402
import pytensor  # noqa: E402
import pytensor.tensor as pt  # noqa: E402
import simulate as sim  # noqa: E402
from scipy import stats  # noqa: E402

g = sim.geometry()
_, d, _ = sim.simulate(g, 29)
seen = np.flatnonzero(g["n_obs"] >= 1)
nS = len(seen)
back = np.full(len(g["c"]), -1)
back[seen] = np.arange(nS)
ev, K, n = back[g["ev_d"]], np.asarray(d["K_ev"], float), g["ev_n"].astype(float)
t0 = time.time()
m = mm.build(g, d, recording_field=True)
pot = {v.name: v for v in m.potentials}
print("potentials", sorted(pot), "| phi", m.phi, f"| built in {time.time() - t0:.0f} s")
# satellite part as a function of log event share + error (x), recurring share (r) and kappa, with the model's own code
x, r, kp = pt.dvector(), pt.dvector(), pt.dscalar()
with m:
    S = mm.form_d(K, np.log(n), x, r, ev, kp, None)
fS = pytensor.function([x, r, kp], [S, *pytensor.grad(S, [x, r, kp])])


def direct(X, R, kap):
    """Plain loops and full sums: per district value, d/dx, d/dr, and d/dkappa."""
    e = np.exp(X)
    l, a, b, c = conv_core(K, n * e[ev], n * R[ev], kap)
    Kt, Nt, N2 = (np.array([f[ev == q].sum() for q in range(nS)]) for f in (K, n, n * n))
    ne = Nt**2 / N2
    v, dx, dr, dk = np.bincount(ev, l, nS), np.bincount(ev, a * n, nS) * e, np.bincount(ev, b * n, nS), c.sum()
    for sg, f in ((1, 1 / (1 - 0.85)), (-1, 1.0)):
        l, a, b, c = naive(Kt, Nt * e, Nt * R, kap * f * ne)
        v, dx, dr, dk = v + sg * l, dx + sg * a * Nt * e, dr + sg * b * Nt, dk + sg * (c * f * ne).sum()
    return v, dx, dr, dk, Kt, ne


vv = m.value_vars
tot = m.logp()
share, rs = m["rec_share"], m["rec_logmed"]
fn = pytensor.function(vv, [*m.replace_rvs_by_values([pot["satellite"], pot["rec_median_prior"], m["rec_share"], m["rec_median"], m["rec_level"], m["rec_sd"]]), tot, *pytensor.grad(tot, vv)], on_unused_input="ignore")
ip = m.initial_point()
nl = np.bincount(ev, minlength=nS)
cv = np.sqrt(np.maximum(np.bincount(ev, n * n, nS) * nl / np.bincount(ev, n, nS) ** 2 - 1, 0))
Kt = np.bincount(ev, K, nS)
groups = {"one look": nl == 1, "no flooded pixel": Kt == 0, "unequal looks (neff/looks < 0.8)": 1 / (1 + cv**2) < 0.8, "over 10,000 pixels": Kt > 10000, "all": np.ones(nS, bool)}
print("districts per group", {a: int(b.sum()) for a, b in groups.items()}, "| smallest neff/looks", round(float((1 / (1 + cv**2)).min()), 2))
for j in range(5):
    q = np.random.default_rng([9, j])
    rate = np.log((Kt + 0.3) / np.bincount(ev, n, nS)) + q.normal(0, 0.7, nS)
    R = np.exp(q.uniform(np.log(1e-9), np.log(1e-2), nS)) if j else np.full(nS, 1e-12)
    kap = float(np.exp(q.uniform(np.log(0.1), np.log(0.8))))
    v, dx, dr, dk, _, ne = direct(rate, R, kap)
    o = fS(rate, R, kap)
    print(f"point {j}, kappa {kap:.3f}: satellite {o[0]:.6f}, direct {v.sum():.6f}, difference {o[0] - v.sum():+.1e}; d kappa relative {abs(o[3] / dk - 1):.1e}")
    for nm, u in groups.items():
        if u.any():
            print(f"    {nm:34s} gradient, largest relative difference: log share {np.max(np.abs(o[1] - dx)[u] / np.maximum(np.abs(dx[u]), 1e-6)):.1e}, recurring share {np.max(np.abs(o[2] - dr)[u] / np.maximum(np.abs(dr[u]), 1e-6)):.1e}")
    if j == 1:  # gradient by finite differences of the direct value, one district per group
        for nm, u in groups.items():
            i = int(np.flatnonzero(u)[0]) if u.any() else None
            if i is None:
                continue
            h = 1e-5
            up, dn = rate.copy(), rate.copy()
            up[i] += h
            dn[i] -= h
            print(f"    finite difference, {nm}: {(direct(up, R, kap)[0][i] - direct(dn, R, kap)[0][i]) / (2 * h):.6f} against {o[1][i]:.6f}")
    p = {a: ip[a] + q.normal(0, 0.2, np.shape(ip[a])) for a in ip}
    o = fn(*[p[z.name] for z in vv])
    med = np.exp(p["rec_logmed"])
    print(f"    built model: median prior {float(o[1]):.8f}, scipy {(stats.halfnorm.logpdf(med, scale=0.01) + np.log(med)).sum():.8f}; mean level = median x exp(spread^2/2) to {np.abs(o[4] / (med * np.exp(o[5] ** 2 / 2)) - 1).max():.1e}; log density finite {np.isfinite(o[6])}, gradients finite {all(np.isfinite(z).all() for z in o[7:])}")
