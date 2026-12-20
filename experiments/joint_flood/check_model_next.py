"""Exactness check: the conditional form of levels, slopes and field weights against direct dense Gaussian formulas, and gradient speed. No real flood record is used."""
import sys
import time
import numpy as np
T0 = time.time()
sys.path.insert(0, "experiments/joint_flood")
import model as old
import model_next as new
import simulate as sm
from scipy.linalg import cho_factor, cho_solve

g = sm.geometry()
t, d, tr = sm.simulate(g, 7)
m = new.build(g, d, recording_field=True)
ip = m.initial_point()
print('built', round(time.time() - T0), 's', flush=True)
rng = np.random.default_rng(0)
seen = np.flatnonzero(g["n_obs"] >= 1)
c = g["c"]
rp = m.compile_fn(m.replace_rvs_by_values([m["rates_prior"], m["level"], m["beta"], m["z"]]), inputs=m.value_vars, on_unused_input="ignore", point_fn=True)

print('compiled', round(time.time() - T0), 's', flush=True)

def dense(noise, rho, ell, ls):
    smooth = noise / np.sqrt(1 - rho) * np.sqrt(rho)
    cols = [1.5 * (c[seen][:, None] == np.arange(g["C"])), 0.5 * g["F"][seen]]
    for k in range(g["C"]):
        i = c == k
        phi, w2 = old.basis(g["lon"][i], g["lat"][i])
        full = np.zeros((len(c), 100))
        full[i] = (phi - phi.mean(0)) * old.spectral_weights(ell, w2) * smooth
        cols.append(full[seen])
    W = np.column_stack(cols)
    A = np.eye(W.shape[1]) + W.T @ W / noise**2
    y = ls + 3.0
    cf = cho_factor(A, lower=True)
    b = W.T @ y / noise**2
    mean = cho_solve(cf, b)
    return -0.5 * (y @ y / noise**2 - b @ mean) - len(y) * np.log(noise) - np.log(np.diag(cf[0])).sum(), mean

for noise, rho, ell in ((0.2, 0.89, 0.33), (0.9, 0.3, 0.5)):
    ls = tr["ll"][seen] + 0.1 * rng.normal(size=len(seen))
    p = dict(ip, log_lam_seen=ls)
    p[m.rvs_to_values[m["noise"]].name] = np.array(np.log(noise))
    p[m.rvs_to_values[m["rho"]].name] = np.array(np.log(rho / (1 - rho)))
    p[m.rvs_to_values[m["ell"]].name] = np.array(np.log(ell))
    v = rp(p)
    print('evaluated', round(time.time() - T0), 's', flush=True)
    lp, mean = dense(noise, rho, ell, ls)
    C, nF = g["C"], g["F"].shape[1]
    print("log prior of the rates: model", float(v[0]), "dense", lp, "| largest gap level", np.abs(v[1] - (-3 + 1.5 * mean[:C])).max(), "beta", np.abs(v[2] - 0.5 * mean[C:C + nF]).max(), "z", np.abs(v[3].ravel() - mean[C + nF:]).max(), flush=True)
for nm, mod in (("old", old), ("new", new)):
    mm = mod.build(g, d, recording_field=True)
    f = mm.logp_dlogp_function(ravel_inputs=True)
    f.set_extra_values({})
    from pymc.blocking import DictToArrayBijection
    x = DictToArrayBijection.map(mm.initial_point())
    f(x)
    t0 = time.time()
    for _ in range(30):
        f(x)
    print(nm, round(time.time() - T0), 's', "ms per gradient", round((time.time() - t0) / 30 * 1000, 1), "finite", np.isfinite(f(x)[0]))
