"""Exactness check for model_wide.py (as check_model_guided.py). For fixed size parameters, the density of the rates implied by the sampler's standard normals plus the two guide terms must
equal the prior density of the rates (dense formula) up to rounding: log N(e) + evidence + guide_out - log|d(w, rates)/d e| = log prior(w, rates). Speed too."""
import sys
import time
import numpy as np
import pytensor.tensor as pt
sys.path.insert(0, "experiments/joint_flood")
import model_wide as new
import simulate as sm
from pymc.blocking import DictToArrayBijection

T0 = time.time()
g = sm.geometry()
t, d, tr = sm.simulate(g, int(sys.argv[1]))
m = new.build(g, d, recording_field=True)
ip = m.initial_point()
names = ["guide_evidence", "guide_out", "log_lam_seen", "level", "beta", "z"]
f = m.compile_fn(m.replace_rvs_by_values([m[n] for n in names]), inputs=m.value_vars, on_unused_input="ignore", point_fn=True)
seen = np.flatnonzero(g["n_obs"] >= 1)
c, C = g["c"], g["C"]
upos = np.searchsorted(np.unique(g["unit"][seen]), g["unit"][seen])
V = m.guide_var
print("shared error", m.shared, "guide variance", np.quantile(V, [0, 0.5, 1]).round(3))
rng = np.random.default_rng(0)
for noise, rho, ell in ((0.2, 0.89, 0.33), (0.9, 0.3, 0.5)):
    smooth = noise / np.sqrt(1 - rho) * np.sqrt(rho)
    phis = []
    for k in range(C):
        i = c == k
        phi, w2 = new.fine_basis(g["lon"][i], g["lat"][i])
        full = np.zeros((len(c), len(w2)))
        full[i] = (phi - phi.mean(0)) * new.spectral_weights(ell, w2) * smooth
        phis.append(full[seen])
    X = np.column_stack([new.LSD * (c[seen][:, None] == np.arange(C)), 0.5 * g["F"][seen], *phis])
    Wt = 1 / (V + noise**2)
    logdetA = np.linalg.slogdet(np.eye(X.shape[1]) + (X * Wt[:, None]).T @ X)[1]
    const = []
    for _ in range(3):
        p = dict(ip)
        p[m.rvs_to_values[m["noise"]].name] = np.array(np.log(noise))
        p[m.rvs_to_values[m["rho"]].name] = np.array(np.log(rho / (1 - rho)))
        p[m.rvs_to_values[m["ell"]].name] = np.array(np.log(ell))
        ss = 0.0
        for n in ("e_z", "e_level", "e_beta", "e_rate"):
            p[n] = rng.normal(size=p[n].shape)
            ss += (p[n] ** 2).sum()
        ev, go, ls, lev, be, z = f(p)
        w = np.concatenate([(lev - new.L0) / new.LSD, be / 0.5, z.ravel()])
        prior = -0.5 * (w**2).sum() - 0.5 * ((ls - new.L0 - X @ w) ** 2).sum() / noise**2 - len(seen) * np.log(noise)
        logjac = -0.5 * logdetA + 0.5 * np.log(1 / (1 / V + 1 / noise**2)).sum()
        const.append(-0.5 * ss + float(ev) + float(go) - logjac - prior)
    print("difference from the prior, three random points (must be one constant, equal for both parameter settings):", const, flush=True)
fn = m.logp_dlogp_function(ravel_inputs=True)
fn.set_extra_values({})
x = DictToArrayBijection.map(ip)
fn(x)
t0 = time.time()
for _ in range(20):
    v = fn(x)
print("ms per gradient", round((time.time() - t0) / 20 * 1000, 1), "finite", np.isfinite(v[0]), np.isfinite(v[1]).all(), "total s", round(time.time() - T0))
