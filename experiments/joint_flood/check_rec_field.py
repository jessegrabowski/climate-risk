"""Check of rec_field.py on simulated sets, naming part only (flood rates held at their true values, plus a satellite-like rough version to place the guide).
exact: the guided form's log density, with the change of variables taken out, must equal the plain form's at any point.   sample: mixing of both forms."""
import sys
import time

import arviz as az
import numpy as np
import pymc as pm

sys.path.insert(0, "experiments/joint_flood")
import model as jm
import rec_field as rf
import simulate as sm

mode, sets = sys.argv[1], [int(x) for x in sys.argv[2:]]
g = sm.geometry()
c, C = g["c"], g["C"]
PR = [(i, phi - phi.mean(0), w2) for i, (phi, w2) in ((np.flatnonzero(c == k), jm.basis(g["lon"][c == k], g["lat"][c == k])) for k in range(C))]
for s in sets:
    t, d, tr = sm.simulate(g, s)
    rough = tr["llc"] * (g["n_obs"] >= 1) + np.random.default_rng(1).normal(0, 0.5, len(c)) * (g["n_obs"] >= 1)
    ms = {}
    for guided in (False, True):
        t0 = time.time()
        with pm.Model() as m:
            rf.recording(g, d, tr["llc"], PR, ll_rough=jm.centre(rough, c), guided=guided)
        ms[guided] = m
        print(f"set {s} guided={guided} build {time.time() - t0:.0f} s", getattr(m, "rec_guide", ""), flush=True)
    if mode == "exact":
        old, new = ms[False], ms[True]
        lo = old.compile_logp()
        ln = new.compile_logp()
        fz = new.compile_fn(new.replace_rvs_by_values([new["z_rec"], new.rec_logdet]), inputs=new.value_vars, on_unused_input="ignore", point_fn=True)
        rng = np.random.default_rng(3)
        for scale in (0.0, 0.5, 1.0, 1.0, 2.0):
            p = {k: v + scale * rng.normal(size=np.shape(v)) for k, v in new.initial_point().items()}
            z, ld = fz(p)
            q = {k: v for k, v in p.items() if k != "e_rec"} | {"z_rec": z}
            print("  guided", round(float(ln(p)), 6), "plain + change of variables", round(float(lo(q)) - float(ld), 6), "difference", float(ln(p)) - float(lo(q)) + float(ld), flush=True)
    else:
        for guided, m in ms.items():
            t0 = time.time()
            f = sm.fit(m, 500)
            p = sm.dataset(f)
            for k in ("sigma_rec", "ell_rec", "alpha_flood", "alpha_tech"):
                a = p[k].values
                print(f"  guided={guided} {k:12s} true {t[k]:.3f} median {np.median(a):.3f} 89% {np.quantile(a, 0.055):.3f} to {np.quantile(a, 0.945):.3f} r-hat {float(az.rhat(a)):.3f} ess {float(az.ess(a)):.0f}", flush=True)
            zz = np.array([float(az.ess(p["z_rec"].values[:, :, k, j])) for k in range(C) for j in range(0, 100, 5)])
            print(f"  guided={guided} weights' smallest ess {zz.min():.0f}; divergences {int(f.sample_stats.diverging.sum())}; seconds {time.time() - t0:.0f}; steps per draw {float(f.sample_stats.n_steps.mean()):.0f}", flush=True)
