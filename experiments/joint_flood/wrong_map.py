"""Wrong-map placebo (16 Dec 2026, Jan: "yes wrong map placebo"; design and predictions in cc-status.md before any run).

The EM-DAT naming term alone (rec_field.recording, as in the joint model: covariate slopes, recording field, country-varying loading alpha on the centred log rate),
fitted against a FIXED rate map. Maps, one fit each:
  truth   the true centred log rate (simulated sets only): checks that the naming-only fit recovers alpha
  sat     satellite-only map: each seen district's log flooded share per look (model_final.guide, satellite looks only), smoothed by a fixed Gaussian-process mean on the
          flood field's sine basis (per-country level, sd 1.5, length-scale 0.2, noise variance per district from its looks); numbers fixed before any run, not tuned
  scr1-5  sat scrambled: within each country the sine coefficients get random signs (seeds 1-5), which keeps the variation at each scale but moves it; values then
          rank-matched to sat's own values in that country (same distribution exactly). No district-by-district shuffle.
  none    no map (alpha = 0): the baseline for the LOO gain
Read: alpha (mean over countries) and the PSIS-LOO gain over "none" on sat and on each scramble; sat net of the scrambles. Reading rule r-hat <= 1.01, ESS >= 400.
Usage (through the scheduler): pixi run python -u -I experiments/joint_flood/wrong_map.py 25     (0 = the real SEA records; only after the simulation is read)
"""

import gc
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

import model_final as mf
import rec_field
import simulate as sim
from model import spectral_weights

S = int(sys.argv[1])
OUT = Path("results/2026-12-13-joint-flood/placebo")
OUT.mkdir(parents=True, exist_ok=True)
SD, ELL, LEVEL_SD = 1.5, 0.2, 10.0  # fixed before any run (cc-status 16 Dec)
N_SCR = 5
rec_field.SAVE_NAMED = True

g = sim.geometry()
c, C, n = g["c"], g["C"], len(g["c"])
if S == 0:
    r = pickle.loads(Path("data/processed/joint_flood/records_sea.pkl").read_bytes())
    assert list(r["isos"]) == list(g["isos"])
    d, tr = dict(K=r["K"], flood=r["flood"]), None
else:
    t, d, tr = sim.simulate(g, S)


def sat_map():
    """Satellite-only centred log rate for every district (Gaussian-process mean of the guide values, fixed settings); also returns the coefficients per country."""
    seen = np.flatnonzero(g["n_obs"] >= 1)
    units = np.unique(g["unit"][seen])
    upos = np.searchsorted(units, g["unit"][seen])
    N, Ks = g["views"][seen].astype(float), d["K"][seen].astype(float)
    y, var, _, _ = mf.guide(g, Ks.sum(1), N.sum(1), upos, seen)  # as model_final.build passes it (pixel-views per district); default kappa 0.4, info 1
    yv, vv = np.full(n, np.nan), np.full(n, np.nan)
    yv[seen], vv[seen] = y, var
    out, parts = np.zeros(n), []
    for k in range(C):
        i = np.flatnonzero(c == k)
        phi, w2 = mf.fine_basis(g["lon"][i], g["lat"][i])
        B = phi * (SD * spectral_weights(ELL, w2))[None, :]
        A = np.column_stack([np.ones(len(i)), B])
        s = ~np.isnan(yv[i])
        if not s.any():
            parts.append((i, B, np.zeros(B.shape[1])))
            continue
        P = np.diag(np.r_[1 / LEVEL_SD**2, np.ones(B.shape[1])])
        W = 1 / vv[i][s]
        coef = np.linalg.solve(A[s].T @ (W[:, None] * A[s]) + P, A[s].T @ (W * yv[i][s]))
        out[i] = A @ coef
        parts.append((i, B, coef[1:]))
    return mf.centre(out, c), parts


def scramble(sat, parts, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    for i, B, z in parts:  # 16 Dec dry run: with a very smooth sat map a few coefficients dominate, and one random sign draw can give back +/- sat (|r| up to 0.97);
        best, bc = None, np.inf  # so the signs are redrawn, up to 2,000 times per country, until the rank-matched map's |correlation| with sat is below 0.2 (else the lowest found)
        for _ in range(2000):
            f = B @ (z * rng.choice([-1.0, 1.0], len(z)))
            o = np.empty(len(i))
            o[np.argsort(f)] = np.sort(sat[i])  # rank-matched: same values as sat in this country, placed in the scrambled order
            r = abs(np.corrcoef(o, sat[i])[0, 1]) if sat[i].std() > 0 and len(i) > 1 else 0.0
            if r < bc:
                best, bc = o, r
            if bc < 0.2:
                break
        out[i] = best
    return out


def nn_index():
    """Nearest other district in the same country (by centroid, km-scaled longitude)."""
    nn = np.arange(n)
    for k in range(C):
        i = np.flatnonzero(c == k)
        if len(i) < 2:
            continue
        x = np.column_stack([g["lon"][i] * np.cos(np.deg2rad(g["lat"][i].mean())), g["lat"][i]])
        D = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(D, np.inf)
        nn[i] = i[D.argmin(1)]
    return nn


def checks(mp, sat, nn):
    has = np.bincount(c, minlength=C) > 1
    corr = {str(g["isos"][k]): round(float(np.corrcoef(mp[c == k], sat[c == k])[0, 1]), 3) for k in range(C) if has[k] and sat[c == k].std() > 0}
    return dict(corr_with_sat=corr, neighbour_corr=round(float(np.corrcoef(mp, mp[nn])[0, 1]), 3))


PR = [(i, phi - phi.mean(0), w2) for i, (phi, w2) in ((np.flatnonzero(c == k), mf.basis(g["lon"][c == k], g["lat"][c == k])) for k in range(C))]


def fit(llc):
    import arviz as az
    import nutpie
    import pymc as pm

    lam = llc is not None
    with pm.Model() as m:
        rec_field.recording(g, d, llc if lam else np.zeros(n), PR, recording_field=True, use_tech=False, lam_in_emdat=lam, ll_rough=llc if lam else np.zeros(n))
    names = [v.name for v in m.free_RVs + m.deterministics]
    t0 = time.time()
    f = nutpie.sample(nutpie.compile_pymc_model(m, backend="numba", var_names=names), chains=4, cores=4, tune=500, draws=1000, seed=1, target_accept=0.9, save_warmup=False, progress_bar=False)
    sec = round(time.time() - t0)
    ps = sim.dataset(f)
    diag = az.summary(ps, var_names=[k for k in ps.data_vars if k != "lik_flood"], kind="diagnostics")
    lik = ps["lik_flood"].values.reshape(-1, ps["lik_flood"].shape[-1]).astype("f4")
    res = dict(seconds=sec, divergences=int(f.sample_stats["diverging"].sum()), max_rhat=float(diag["r_hat"].max()), worst=str(diag["r_hat"].idxmax()), min_ess=float(diag["ess_bulk"].min()),
               converged=bool(diag["r_hat"].max() <= 1.01 and diag["ess_bulk"].min() >= 400), elpd_plain=float(lik.astype("f8").mean(0).sum()))
    if lam:
        a0 = ps["alpha_flood"].values.ravel()
        res |= dict(alpha=round(float(a0.mean()), 3), alpha_q05=round(float(np.quantile(a0, 0.05)), 3), alpha_q95=round(float(np.quantile(a0, 0.95)), 3),
                    alpha_c=ps["alpha_c_flood"].values.reshape(-1, C).mean(0).round(3).tolist())
    del f, ps, m
    gc.collect()
    return res, lik


def loo(lik):
    import arviz as az

    lo = az.loo(az.from_dict({"posterior": {"x": np.zeros((1, lik.shape[0]))}, "log_likelihood": {"y": lik[None]}}), pointwise=True)
    return np.asarray(lo.elpd_i, float), int((np.asarray(lo.pareto_k) > 0.7).sum())


sat, parts = sat_map()
nn = nn_index()
maps = {"sat": sat} | {f"scr{s}": scramble(sat, parts, s) for s in range(1, N_SCR + 1)}
if tr is not None:
    maps = {"truth": tr["llc"]} | maps
maps["none"] = None
res = dict(set=S, n_events=len(d["flood"][0]), settings=dict(sd=SD, ell=ELL, scrambles=N_SCR), checks={k: checks(v, sat, nn) for k, v in maps.items() if v is not None})
if tr is not None:
    res["alpha_true"] = round(float(t["alpha_flood"]), 3)
    res["alpha_c_true"] = np.round(tr["alpha_c"], 3).tolist()
    res["shrink_slope"] = round(float((sat * tr["llc"]).sum() / (sat**2).sum()), 3)  # slope of the true centred rate on the sat map: the expected shrinkage of alpha on sat
    res["expected_alpha_sat"] = round(res["alpha_true"] * res["shrink_slope"], 3)
    res["corr_sat_truth"] = round(float(np.corrcoef(sat, tr["llc"])[0, 1]), 3)
print(json.dumps({k: v for k, v in res.items() if k != "checks"}), flush=True)
import os  # noqa: E402

res["maps"] = list(maps)

if os.environ.get("WM_DRY"):  # maps and checks only, no fits
    print(json.dumps(res["checks"]), flush=True)
    sys.exit(0)
np.savez_compressed(OUT / f"maps_{S:02d}.npz", **{k: v.astype("f4") for k, v in maps.items() if v is not None})
ONE = sys.argv[sys.argv.index("--one") + 1] if "--one" in sys.argv else None
if ONE is not None:  # child: fit one map in its own process (16 Dec: memory grew by about 0.4 GB per fit in one process; set 25 was killed at the 2.5 GB cap in its 5th fit)
    try:
        r1, lik = fit(maps[ONE])
        np.savez_compressed(OUT / f"lik_{S:02d}_{ONE}.npz", lik=lik)
    except Exception as e:
        r1 = dict(error=repr(e)[:300])
    (OUT / f"one_{S:02d}_{ONE}.json").write_text(json.dumps(r1))
    sys.exit(0)
import subprocess  # noqa: E402

old = json.loads((OUT / f"wrong_map_{S:02d}.json").read_text()).get("fits", {}) if (OUT / f"wrong_map_{S:02d}.json").exists() else {}
fits, pw = {}, {}
del d, maps
gc.collect()
for k in res["maps"]:
    if "error" not in old.get(k, {"error": 1}) and (OUT / f"lik_{S:02d}_{k}.npz").exists():
        fits[k] = {x: v for x, v in old[k].items() if x not in ("pareto_k_above_07", "elpd_loo")}  # fitted before the one-process change (same code, same seed)
    else:
        subprocess.run([sys.executable, "-u", "-I", __file__, str(S), "--one", k], check=False)
        f1 = OUT / f"one_{S:02d}_{k}.json"
        fits[k] = json.loads(f1.read_text()) if f1.exists() else dict(error="child process ended without a result")
    if "error" not in fits[k]:
        pw[k], fits[k]["pareto_k_above_07"] = loo(np.load(OUT / f"lik_{S:02d}_{k}.npz")["lik"])
        fits[k]["elpd_loo"] = round(float(pw[k].sum()), 2)
    print(k, json.dumps(fits[k]), flush=True)
    res["fits"] = fits
    (OUT / f"wrong_map_{S:02d}.json").write_text(json.dumps(res, indent=1))
if "none" in pw:
    gain = {}
    for k in pw:
        if k != "none":
            dd = pw[k] - pw["none"]
            gain[k] = dict(gain=round(float(dd.sum()), 2), se=round(float(np.sqrt(len(dd) * dd.var())), 2))
    res["loo_gain_over_none"] = gain
    sc = [k for k in gain if k.startswith("scr")]
    if "sat" in gain and sc:
        res["sat_net_of_scrambles"] = dict(loo_gain=round(gain["sat"]["gain"] - float(np.mean([gain[k]["gain"] for k in sc])), 2), scramble_gain_sd=round(float(np.std([gain[k]["gain"] for k in sc], ddof=1)), 2))
al = {k: v["alpha"] for k, v in fits.items() if "alpha" in v}
sc = [k for k in al if k.startswith("scr")]
if "sat" in al and sc:
    res["alpha_sat_net_of_scrambles"] = dict(net=round(al["sat"] - float(np.mean([al[k] for k in sc])), 3), scramble_mean=round(float(np.mean([al[k] for k in sc])), 3), scramble_sd=round(float(np.std([al[k] for k in sc], ddof=1)), 3))
(OUT / f"wrong_map_{S:02d}.json").write_text(json.dumps(res, indent=1))
(sim.OUT / f"fit_check_{S:02d}_map.json").write_text(json.dumps(res, indent=1))  # the scheduler's done marker
print(json.dumps({k: v for k, v in res.items() if k not in ("checks", "fits")}), flush=True)
