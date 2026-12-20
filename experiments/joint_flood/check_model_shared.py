"""Checks of model_shared.py on simulated data, without a fit. 1: is the predicted error of the satellite averages as large as the actual one, also for its smooth
directions? 2: ordinary weights and no error field give model_guided's satellite term. 3: finite, size, speed."""
import sys
import time
import numpy as np
sys.path.insert(0, "experiments/joint_flood")
import model_guided as old
import model_shared as new
import simulate as sm
from pymc.blocking import DictToArrayBijection

g = sm.geometry()
seen = np.flatnonzero(g["n_obs"] >= 1)
n = len(g["c"])
for s in (0, 7, 12, 16, 18, 20, 21):
    t, d, tr = sm.simulate(g, s)
    A, var, wt, info = new.shared_error(g, d["K_ev"])
    print("set", s, t["pattern"], info, "weights", np.quantile(wt, [0.05, 0.5, 0.95]).round(2))
    if s >= 20:
        if True:
            # actual error: average relative size per district against the expected pixels under the truth
            ms = tr["share"]
            e = np.log(np.maximum(np.bincount(g["ev_d"], d["K_ev"] / np.maximum(g["ev_n"], 1), n) / np.bincount(g["ev_d"], minlength=n).clip(1), 1e-12)[seen] / ms[seen])
            good = np.bincount(g["ev_d"], d["K_ev"], n)[seen] >= 50
            nl = np.bincount(g["ev_d"], minlength=n)[seen]
            ind = np.maximum(info["single"] - info["shared"], 0) / nl
            print("   actual error SD", e[good].std().round(3), "| independent looks would give", np.sqrt((info["single"] / nl)[good].mean()).round(3), "| predicted shared + rest", np.sqrt((var + ind)[good].mean()).round(3))
            for (i, a) in A:
                if a.shape[1] >= 5:
                    w = np.linalg.lstsq(a, np.where(good, e, 0)[i] + 0.5 * var[i], rcond=None)[0][:5]
                    print("     landmass with", len(i), "districts: size of first five smooth directions (should be about 1)", w.round(1))
t, d, tr = sm.simulate(g, 21)
import pytensor.tensor as pt
ls, k = np.log(np.full(len(seen), 0.01)), 0.5
back = np.full(n, -1); back[seen] = np.arange(len(seen))
args = (d["K_ev"], np.log(g["ev_n"]), pt.as_tensor(ls), back[g["ev_d"]], pt.as_tensor(k))
print("satellite term, difference from guided", float(new.negbin_sum(*args).eval()) - float(old.negbin_sum(*args).eval()))
m = new.build(g, d, recording_field=True)
fn = m.logp_dlogp_function(ravel_inputs=True); fn.set_extra_values({})
x = DictToArrayBijection.map(m.initial_point()); v = fn(x)
t0 = time.time()
for _ in range(20): v = fn(x)
print("parameters", len(x.data), "ms per gradient", round((time.time() - t0) * 50, 1), "finite", np.isfinite(v[0]), np.isfinite(v[1]).all())
