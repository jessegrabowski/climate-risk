"""Step 3: why the full-data fits did not converge. Per-chain view, the countries that disagree, and the spread of the multipliers."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("fit", Path("experiments/drought_structure/fit.py").resolve())
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)
jm = fit.jm
np.set_printoptions(precision=3, suppress=True, linewidth=170)
for kind in ("main", "land", "placebo"):
    p = dict(np.load(fit.RESULTS / f"fits/{kind}.npz"))
    d = fit.data_for(kind)
    print(f"\n===== {kind}: centred {p['centred']}, steps per chain {p['steps']}, m_sd r-hat {p['m_sd_rhat']}")
    for v in ("nu", "rho", "kappa", "m_sd_area", "m_sd_yield", "bend_area", "bend_yield", "tau_area", "tau_yield"):
        print(f"{v:12s} per chain", p[v].reshape(4, -1).mean(1), " sd", p[v].reshape(4, -1).std(1))
    for k, o in enumerate(jm.KINDS):
        lm = np.log(p[f"mult_{o}"])
        r, e = jm.convergence(lm)
        print(f"-- {o}: ln multiplier r-hat>1.01 in {(r > 1.01).sum()} of {lm.shape[1]}; beta per chain", p[f"beta_{o}"].reshape(4, -1, 2).mean(1).round(2).tolist())
        resid = lm - p[f"beta_{o}"] @ d["cov"].T
        m = resid.mean(0)
        sd = resid.std(0)
        order = np.argsort(m)
        sig = p[f"sigma_{o}"].mean(0)
        f = jm.response(p, o, np.array([-2.0, -1.0, 1.0, 2.0]))
        print("   f(-2,-1,1,2) per chain\n", f.reshape(4, -1, 4).mean(1))
        x, y = d["x"][:, 0, k], d["y"][:, k]
        for lab, sel in (("lowest", order[:10]), ("highest", order[-10:]), ("worst r-hat", np.argsort(-r)[:10])):
            print("  ", lab)
            for c in sel:
                row = d["idx"] == c
                b = np.polyfit(np.clip(x[row], -3, 0), np.clip(y[row], -3 * 1.48 * np.median(abs(y[row])), 3 * 1.48 * np.median(abs(y[row]))), 1)[0] if np.ptp(x[row]) > 0 else 0
                print(f"     {d['iso'][c]} country effect {m[c]:6.2f} (sd {sd[c]:.2f}) r-hat {r[c]:.2f} sigma {sig[c]:.4f} rows {row.sum()} zeros in y {(y[row] == 0).sum()} dry slope (robust OLS) {b:+.3f} per chain {lm[:, c].reshape(4, -1).mean(1)}")
