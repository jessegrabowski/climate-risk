"""model_recurpc against model_recurmf on set 29, before any fit. Modes, one process each: mf, pc (log density terms at the same five points), compare, start (sampler
compiled as in a fit, starting points and their log density). Points 0-3: all country spreads equal. Point 4: unequal spreads (pc only, recurring shares against a hand value)."""

import sys
from pathlib import Path

import model_final as mf
import numpy as np
import simulate as sim
from scipy import stats

mode, out = sys.argv[1], Path(sys.argv[2])
POT = ["satellite", "curve", "guide_evidence", "guide_out"]
if mode == "compare":
    a, b = np.load(out / "cs_mf.npz"), np.load(out / "cs_pc.npz")
    for j in range(4):
        print(f"point {j}: total mf {a['total'][j]:.4f} pc {b['total'][j]:.4f} | pc - mf {b['total'][j] - a['total'][j]:+.6f}, by hand from the spread priors {b['hand'][j] - a['hand'][j]:+.6f}, left over {b['total'][j] - b['hand'][j] - a['total'][j] + a['hand'][j]:+.2e}")
        print("   likelihood parts pc - mf", dict(zip(POT, (b["pots"][j] - a["pots"][j]).tolist())), f"| level prior with Jacobian mf {a['lev'][j]:.6f} pc {b['lev'][j]:.6f} difference {b['lev'][j] - a['lev'][j]:+.1e}",
              f"| recurring shares, largest relative difference {np.abs(b['share'][j] / a['share'][j] - 1).max():.1e}")
    print("point 4, unequal spreads: recurring shares against the hand value, largest relative difference", np.abs(b["share"][4] / b["hand_share"] - 1).max(), "| gradients finite mf", bool(a["grad"]), "pc", bool(b["grad"]))
    sys.exit()

g = sim.geometry()
_, d, _ = sim.simulate(g, 29)
seen = np.flatnonzero(g["n_obs"] >= 1)
c, C = g["c"][seen], g["C"]
cen = mf.mixed_centred(g, d, seen)
kc = np.unique(c[cen])
kn = np.setdiff1d(np.arange(C), kc)
if mode == "start":
    import model_recurpc as mm
    import nutpie
    import rec_start

    m = mm.build(g, d, recording_field=True)
    comp = nutpie.compile_pymc_model(m, backend="numba", var_names=[v.name for v in m.free_RVs + m.deterministics])
    comp, est, sets = rec_start.with_starts(comp, m, g, d, cen, seen, seed=1)
    off = rec_start.offsets(m)
    print("dimensions", comp.n_dim, "own spread of centred countries", {str(g["isos"][k]): round(v, 3) for k, v in est["spread_by"].items()})
    for j in range(4):
        x = comp.initial_point_func(j)
        sl = lambda k, x=x: x[slice(*off[k])].round(2).tolist()  # noqa: E731
        print(j, "finite", bool(np.isfinite(x).all()), {k: sl(k) for k in ("rec_logmed", "log_rec_sd_c", "rec_sd_mid", "rec_sd_between_log__", "e_rec_sd")}, "level starts", sets[j]["level"].round(2).tolist())
    sys.exit()

import importlib  # noqa: E402

import pytensor  # noqa: E402

m = importlib.import_module("model_recur" + mode).build(g, d, recording_field=True)
pot = {v.name: v for v in m.potentials}
vv = m.value_vars
total = m.logp()
lev = m.logp(vars=[m["rec_level"]], sum=True) if mode == "mf" else m.replace_rvs_by_values([pot["rec_level_prior"]])[0]
extra = m.replace_rvs_by_values([pot[k] for k in POT] + [m["rec_share"]])
fn = pytensor.function(vv, [total, lev, *extra, *pytensor.grad(total, vv)], on_unused_input="ignore")
ip = m.initial_point()
special = {"rec_level_log__", "rec_sd_log__", "log_rec_d", "e_r", "rec_logmed", "log_rec_sd_c", "rec_sd_mid", "rec_sd_between_log__", "e_rec_sd"}
r = dict(total=[], lev=[], pots=[], share=[], hand=[], grad=True, hand_share=None)
for j in range(5):
    if j == 4 and mode == "mf":
        break
    rng = np.random.default_rng([7, j])
    p = {k: ip[k] + rng.normal(0, 0.3, np.shape(ip[k])) for k in sorted(set(ip) - special)}  # same order and numbers in both models
    rng = np.random.default_rng([8, j])
    L, tau, er, mid, om = np.log(rng.uniform(1e-4, 0.01, C)), np.full(C, rng.uniform(0.3, 1.5)), rng.normal(size=len(seen)), rng.normal(-0.9, 0.5), rng.uniform(0.2, 0.8)
    if j == 4:
        tau = rng.uniform(0.2, 1.6, C)
    lf = tau[c] * er - 0.5 * tau[c] ** 2
    p["log_rec_d"], p["e_r"] = (L[c] + lf)[cen], er[~cen]
    if mode == "mf":
        p |= {"rec_level_log__": L, "rec_sd_log__": np.log(tau[0])}
        r["hand"].append(stats.halfnorm.logpdf(tau[0], scale=0.5) + np.log(tau[0]))
    else:
        lt = np.log(tau)
        p |= {"rec_logmed": L - 0.5 * tau**2, "log_rec_sd_c": lt[kc], "rec_sd_mid": mid, "rec_sd_between_log__": np.log(om), "e_rec_sd": (lt[kn] - mid) / om}
        m0, ms, ws = mf.REC_SPREAD_PRIOR
        r["hand"].append(stats.norm.logpdf(mid, m0, ms) + stats.halfnorm.logpdf(om, scale=ws) + np.log(om) + stats.norm.logpdf(lt[kc], mid, om).sum() + stats.norm.logpdf((lt[kn] - mid) / om).sum())
    o = fn(*[p[v.name] for v in vv])
    r["total"].append(float(o[0]))
    r["lev"].append(float(np.sum(o[1])))
    r["pots"].append([float(np.sum(x)) for x in o[2 : 2 + len(POT)]])
    r["share"].append(np.asarray(o[2 + len(POT)]))
    r["grad"] &= all(np.isfinite(x).all() for x in o[3 + len(POT) :])
    if j == 4:  # recurring share by hand: pixel-view weights by HAND bin, the lowest two bins times exp(rec_low)
        V = g["views"][seen] / g["views"][seen].sum(1, keepdims=True)
        lo = np.arange(V.shape[1]) <= 1
        r["hand_share"] = np.exp(L[c] + lf) * (V * np.where(lo, np.exp(p["rec_low"][c])[:, None], 1.0)).sum(1)
print(mode, "spread parts", [v.name for v in m.free_RVs if "rec" in v.name], "totals", np.round(r["total"], 3).tolist())
np.savez(out / f"cs_{mode}.npz", **{k: v for k, v in r.items() if v is not None})
