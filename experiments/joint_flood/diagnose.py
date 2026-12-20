"""Which terms mix badly, and with what do they trade off? Refit one simulated set keeping the draws. Usage: diagnose.py SET [--draws N]"""
import argparse
import sys
import time

import arviz as az
import numpy as np
import pandas as pd

sys.path.insert(0, "experiments/joint_flood")
import model as jm
import simulate as sm

ap = argparse.ArgumentParser()
ap.add_argument("set", type=int)
ap.add_argument("--draws", type=int, default=500)
a = ap.parse_args()
g = sm.geometry()
t, d, tr = sm.simulate(g, a.set)
t0 = time.time()
f = sm.fit(jm.build(g, d, recording_field=True), a.draws)
p = sm.dataset(f)
st = f.sample_stats
print("seconds", round(time.time() - t0), "divergences", int(st["diverging"].sum()), "steps per draw", float(st["n_steps"].mean()) if "n_steps" in st else "?", flush=True)
sc = [k for k in p.data_vars if k not in ("log_lam", "log_lam_seen", "e_gap", "e_z")]
dg = az.summary(p, var_names=sc, kind="diagnostics").sort_values("r_hat", ascending=False)
print(dg.head(25).to_string())
out, rows = sm.recovery(g, t, d, tr, f, "field")
print(out)
old = pd.read_csv(sm.OUT / f"version1_stopped/par_field_{a.set:02d}.csv").set_index(["parameter", "index"])
new = pd.DataFrame(rows).set_index(["parameter", "index"])
print("shift of the median against version 1, in units of its 89% width; ratio of widths")
w = old.hi89 - old.lo89
print(pd.DataFrame(dict(shift=(new["median"] - old["median"]) / w, width=(new.hi89 - new.lo89) / w)).round(2).T.to_string())
g_ = lambda k: p[k].stack(s=("chain", "draw")).transpose(..., "s").values  # noqa: E731
L = g_("log_lam")
seen = g["n_obs"] >= 1
lam = az.summary(p, var_names=["log_lam"], kind="diagnostics")
r, e = lam["r_hat"].to_numpy(), lam["ess_bulk"].to_numpy()
for nm, m in (("seen", seen), ("unseen", ~seen)):
    print(nm, "log_lam r-hat median/99%/max", np.quantile(r[m], [0.5, 0.99, 1]).round(3), "above 1.01:", round(float((r[m] > 1.01).mean()), 3), "ESS min", e[m].min())
Lc = p["log_lam"].copy()
x = Lc.values
for k in range(g["C"]):
    x[..., g["c"] == k] -= x[..., g["c"] == k].mean(-1, keepdims=True)
lamc = az.summary(Lc.to_dataset(name="within"), kind="diagnostics")
print("within-country log_lam r-hat 99%/max", np.quantile(lamc["r_hat"], [0.99, 1]).round(3), "ESS min", lamc["ess_bulk"].min())
units = np.unique(g["unit"][seen])
S = g_("s")
print("per unit: corr(mean log_lam of the unit, first three segments of the curve and the curve's total to mid height)")
for i, u in enumerate(units):
    m = seen & (g["unit"] == u)
    lv = L[m].mean(0)
    mid = (g["Lb"][u].astype(float) @ S[i])[20]
    print(i, g["unit_names"][u], [round(float(np.corrcoef(lv, S[i, j])[0, 1]), 2) for j in range(3)], round(float(np.corrcoef(lv, mid)[0, 1]), 2), "sd of level", round(float(lv.std()), 2), "sd of rate at mid height", round(float((lv - mid).std()), 2))
h = {k: np.log(g_(k)) for k in ("sigma", "ell", "sigma_rec", "ell_rec")} | {"rho": np.log(g_("rho") / (1 - g_("rho")))}
k = list(h)
print("hyperparameter correlations", k)
print(np.corrcoef([h[i] for i in k]).round(2))
zn = (g_("z") ** 2).mean((0, 1))
zr = (g_("z_rec") ** 2).mean((0, 1))
print("field weights' size vs sigma, rho, ell:", [round(float(np.corrcoef(zn, h[i])[0, 1]), 2) for i in ("sigma", "rho", "ell")], "rec:", [round(float(np.corrcoef(zr, h[i])[0, 1]), 2) for i in ("sigma_rec", "ell_rec")])
