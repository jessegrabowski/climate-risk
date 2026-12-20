"""model_recurfix before any fit. Modes: op (the log-gamma-average function), sets (sets 29 and 31: simulation and calibration), model (built model against separate calculations)."""
import sys

import numpy as np
from scipy import stats

mode = sys.argv[1]
if mode == "op":
    import mpmath as mp
    import pytensor
    import pytensor.tensor as pt
    from log_gamma_avg import log_gamma_average, log_quantile

    rng = np.random.default_rng(3)
    mp.mp.dps = 40
    worst = 0.0
    for u, v in [(-6, 5), (-3, 2), (-1, 1), (0, 0.3), (2, 5), (5, 0.1), (-8, 0.02), (1, 0.001), (7, 20)]:  # 40 digits: distribution function at the returned quantile against Phi(u)
        y, a = mp.mpf(float(log_quantile(u, v))), 1 / mp.mpf(v)
        x = mp.e**y * a
        p = mp.gammainc(a, 0, x, regularized=True) if u < 0 else mp.gammainc(a, x, mp.inf, regularized=True)
        dens = mp.e ** (a * mp.log(x) - x - mp.loggamma(a))  # d p / d y
        worst = max(worst, float(abs((p - mp.ncdf(-abs(u))) / dens)))
    print(f"exact function against 40 digits: largest error of the log value {worst:.1e}")
    u, lv = np.clip(rng.normal(size=200000) * 1.5, -8, 8), rng.uniform(np.log(1e-4), np.log(40), 200000)
    U, V = pt.dvector(), pt.dvector()
    o = log_gamma_average(U, V)
    f = pytensor.function([U, V], [o, *pytensor.grad(o.sum(), [U, V])])
    y, du, dv = f(u, lv)
    ex = log_quantile(u, np.exp(lv))
    e = np.abs(y - ex) / np.maximum(np.exp(lv / 2), np.abs(ex))
    print(f"interpolation against the exact function, 200,000 points: largest error {np.abs(y - ex).max():.1e}, relative to the larger of SD and value {e.max():.1e}")
    h = 1e-4
    a, b = (log_quantile(u + h, np.exp(lv)) - log_quantile(u - h, np.exp(lv))) / (2 * h), (log_quantile(u, np.exp(lv + h)) - log_quantile(u, np.exp(lv - h))) / (2 * h)
    s = np.exp(lv / 2)
    print(f"derivatives against finite differences of the exact function: d u {np.max(np.abs(a - du) / np.abs(a)):.1e} (relative), d log v {np.max(np.abs(b - dv) / np.maximum(np.abs(b), s)):.1e} (relative to the larger of SD and value)")
    z = stats.norm.ppf((np.arange(400000) + 0.5) / 400000)
    for v in (1e-5, 0.01, 0.3, 1, 5):
        y = f(z, np.full(len(z), np.log(v)))[0]
        print(f"variance {v}: mean of exp(err) {np.exp(y).mean():.4f} (1), variance {np.exp(y).var():.4g}, mean of err {y.mean():.3f}, SD of err {y.std():.3f}, normal had {-v / 2:.3f} and {np.sqrt(v):.3f}")
    print("edge: finite at u = +-40, v = 1e-9 and 1e3:", np.isfinite(np.concatenate(f(np.array([-40.0, 40, -40, 40]), np.log([1e-9, 1e-9, 1e3, 1e3])))).all())
    sys.exit()

import importlib.util  # noqa: E402

import model_final as mf  # noqa: E402
import model_recurfix as mm  # noqa: E402
import simulate as sim  # noqa: E402

g = sim.geometry()
c, iso = g["c"], [str(x) for x in g["isos"]]
seen = np.flatnonzero(g["n_obs"] >= 1)
if mode == "sets":
    sp = importlib.util.spec_from_file_location("old_sim", "/home/jan/work/scratch/simulate_before_set31.py")
    old = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(old)
    S = {29: sim.simulate(g, 29), 31: sim.simulate(g, 31)}
    o = old.simulate(g, 29)
    print("set 29 unchanged by the new code:", np.array_equal(o[1]["K_ev"], S[29][1]["K_ev"]) and np.array_equal(o[1]["K"], S[29][1]["K"]) and np.array_equal(o[2]["ll"], S[29][2]["ll"]) and np.array_equal(o[1]["counts"], S[29][1]["counts"]))
    a, b = S[29], S[31]
    print("31 against 29: yearly counts equal", np.array_equal(a[1]["counts"], b[1]["counts"]), "| named floods equal", sum(np.array_equal(x, y) for x, y in zip(a[1]["flood"][0], b[1]["flood"][0])), "of", len(a[1]["flood"][0]), len(b[1]["flood"][0]), "| centred rates, largest difference", np.abs(a[2]["llc"] - b[2]["llc"]).max())
    for i, (t, d, tr) in S.items():
        z = tr["size_look"]
        K = d["K_ev"].astype(float)
        print(f"set {i}: sizes mean {z.mean():.3f} variance {z.var():.2f}, log SD {np.log(z).std():.2f}, share below 0.01 {np.mean(z < 0.01):.2f}, largest {z.max():.0f}; looks with no flooded pixel {np.mean(K == 0):.2f}; flooded pixels {K.sum():.0f}")
        Kt, N = np.bincount(g["ev_d"], K, len(c)), np.bincount(g["ev_d"], g["ev_n"] * 1.0, len(c))
        m1 = np.bincount(g["ev_d"], g["ev_n"] * z, len(c)) / np.maximum(N, 1)  # true average size per district
        for q in ("IDN", "PHL", "THA", "VNM"):
            j = seen[c[seen] == iso.index(q)]
            e = np.log(np.maximum(m1[j], 1e-12))
            print(f"   {q}: mean log rate {tr['ll'][j].mean():.3f}, true log error mean {e.mean():+.2f} SD {e.std():.2f}, districts with 0 / 1-10 pixels {int((Kt[j] == 0).sum())} / {int(((Kt[j] > 0) & (Kt[j] <= 10)).sum())} of {len(j)}")
        A, var, wt, info = mm.shared_error(g, d["K_ev"])
        print(f"   calibration: left out {info['left_out']}, looks used {info['looks_used']} of {len(K)}; shared {info['shared']}, single {info['single']}, reach {info['reach_km']} km, log SD {info['log_sd']}, error SD 10/50/90% {info['error_sd']}, columns {info['columns']}")
        _, _, _, i2 = mf.shared_error(g, d["K_ev"])
        print(f"   before the change: shared {i2['shared']}, single {i2['single']}, reach {i2['reach_km']} km, error SD {i2['error_sd']}")
    sys.exit()

import pytensor  # noqa: E402
from check_recurtot_direct import direct_satellite  # noqa: E402
from log_gamma_avg import log_quantile  # noqa: E402

_, d, _ = sim.simulate(g, int(sys.argv[2]))
m = mm.build(g, d, recording_field=True)
A, var, _, info = mm.shared_error(g, d["K_ev"])
print("same calibration as in the model:", info["shared"] == m.shared["shared"], "| left out", m.shared["left_out"], "| phi", m.phi, "| potentials", sorted(v.name for v in m.potentials))
pot = {v.name: v for v in m.potentials}
vv = m.value_vars
tot = m.logp()
fn = pytensor.function(vv, [*m.replace_rvs_by_values([pot["satellite"], m["log_lam_seen"], m["rec_share"], m["s"]]), tot, *pytensor.grad(tot, vv)], on_unused_input="ignore")
lp = lambda *z: fn(*z)[4]  # noqa: E731  (one compiled function: a second one for the value alone broke the 3.8 GB cap)
ip = m.initial_point()
units = np.unique(g["unit"][seen])
upos = np.searchsorted(units, g["unit"][seen])
Nr = g["views"][seen] / g["views"][seen].sum(1, keepdims=True).astype(float)
lb0 = mf.low_bins(g)
groups = None
for j in range(5):
    r = np.random.default_rng([20, j])
    p = {a: ip[a] + r.normal(0, 0.2, np.shape(ip[a])) for a in ip}
    p["e_err"] = r.normal(0, 1, np.shape(ip["e_err"]))
    o = fn(*[p[z.name] for z in vv])
    sat, lam, rs, s = o[:4]
    size = float(np.exp(p["err_size_log__"]))
    kap = float(np.exp(p["kappa_log__"]))
    err, at = np.zeros(len(seen)), 0
    for i, a in A:  # separate calculation: exact quantile, plain numpy
        v = np.maximum((a**2).sum(1), 1e-12)
        err[i] = log_quantile(a @ p["e_err"][at : at + a.shape[1]] / np.sqrt(v), np.maximum(size**2 * v, 1e-9))
        at += a.shape[1]
    q = np.exp(-np.stack([(g["Lb"][u] - g["Lb"][u][lb0[u]][None]).astype(float) @ s[k] for k, u in enumerate(units)]))[upos]
    share = (Nr * (1 - np.exp(-np.exp(lam)[:, None] * q))).sum(1)
    v = direct_satellite(g, d, seen, np.log(share) + err, rs, kap, m.phi)
    G = dict(zip([z.name for z in vv], o[5:]))
    out = []
    for nm, idx in (("err_size_log__", ()), ("e_err", (3,)), ("e_err", (400,)), ("e_rate", (100,)), ("kappa_log__", ())):  # gradient of the whole density against finite differences
        h = 1e-5
        val = []
        for sg in (1, -1):
            p2 = {k: np.array(x, float) for k, x in p.items()}
            p2[nm][idx] += sg * h
            val.append(float(lp(*[p2[z.name] for z in vv])))
        fd, an = (val[0] - val[1]) / (2 * h), float(np.asarray(G[nm])[idx])
        out.append(f"{nm}{list(idx) or ''} {an:.4f} / {fd:.4f}")
    print(f"point {j}: error field {err.min():.1f} to {err.max():.1f}; satellite {sat:.6f}, direct {v:.6f}, difference {sat - v:+.1e}; finite {np.isfinite(o[4])}, gradients finite {all(np.isfinite(x).all() for x in o[5:])}; gradient / finite difference: " + ", ".join(out), flush=True)
