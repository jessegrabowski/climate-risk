"""Guide check (16 Dec 2026, asked by the coordinator; prediction stated in cc-status.md before running). Simulated set 27 only, no sampling, no real data.

The guided model samples standard normals e = (e_level, e_z, e_beta, e_rate) and builds x = (level, field weights z, slopes beta, seen rates) from them by a map that is
linear in e for fixed other parameters theta. It adds two potentials (guide_evidence, guide_out) so that, by design,
    G(e, theta) = log N(e) + guide_evidence + guide_out  equals  P(x(e), theta) + log|det dx/de| + a constant that depends on nothing,
where P is the plain (unguided) prior of x: level ~ N(L0, LSD), z ~ N(0, 1), 2 beta ~ N(0, 1), seen log rate ~ N(prediction, noise). Every other term is the same
function of (x, theta) in both versions. This script evaluates G - P - log|det dx/de| at random points that move e and theta; it must be the same number at all.
The Jacobian is taken column by column (the map is linear in e, so differences are exact up to rounding), independently of the formulas in the model.
Run: pixi run python -I experiments/joint_flood/guide_check.py 27
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pymc as pm
import pytensor

import model_curve1save as mod
import model_final as mf
import simulate as sim

SET = int(sys.argv[1]) if len(sys.argv) > 1 else 27
OUT = Path("/home/jan/work/laos-climate-change/results/2026-12-13-joint-flood/sim")
g = sim.geometry()
t, d, tr = sim.simulate(g, SET)
m = mod.build(g, d, recording_field=True)
E = ["e_level", "e_z", "e_beta", "e_rate"]
evars = [m[k] for k in E]
G = m.logp(vars=evars + [m["guide_evidence"], m["guide_out"]], sum=True, jacobian=True)
seen = np.flatnonzero(g["n_obs"] >= 1)
lev, z, beta, ls, pred, noise = (m[k] for k in ("level", "z", "beta", "log_lam_seen", "pred_all", "noise"))
lnorm = lambda v, mu, sd: (-0.5 * ((v - mu) / sd) ** 2 - pytensor.tensor.log(sd) - 0.5 * np.log(2 * np.pi)).sum()  # noqa: E731
P = lnorm(lev, mf.L0, mf.LSD) + lnorm(z, 0.0, 1.0) + lnorm(2 * beta, 0.0, 1.0) + np.log(2.0) * beta.size + lnorm(ls, pred[seen], noise)  # 2 beta ~ N(0, 1): density of beta
x = pytensor.tensor.concatenate([lev.ravel(), z.ravel(), beta.ravel(), ls.ravel()])
ins = m.value_vars
f_GP = pytensor.function(ins, m.replace_rvs_by_values([G, P]), on_unused_input="ignore")
f_x = pytensor.function(ins, m.replace_rvs_by_values([x])[0], on_unused_input="ignore")
ip = m.initial_point()
names = [v.name for v in ins]
rng = np.random.default_rng(0)
sizes = {k: ip[k].size for k in E}
print("free e sizes:", sizes, "| x size:", f_x(*[ip[k] for k in names]).size, flush=True)
rows = []
for p in range(6):
    pt_ = {k: ip[k] + (0.0 if p == 0 else 0.5) * rng.normal(size=ip[k].shape) for k in names}  # point 0: the initial point; others move e and theta together
    vals = [pt_[k] for k in names]
    Gv, Pv = (float(a) for a in f_GP(*vals))
    x0 = f_x(*vals)
    cols = []
    for k in E:
        i = names.index(k)
        flat = pt_[k].ravel()
        for j in range(flat.size):
            v2 = list(vals)
            e2 = flat.copy()
            e2[j] += 1.0
            v2[i] = e2.reshape(pt_[k].shape)
            cols.append(f_x(*v2) - x0)
    J = np.column_stack(cols)
    sign, logdet = np.linalg.slogdet(J)
    rows.append(dict(point=p, G=Gv, P=Pv, logdet=float(logdet), sign=float(sign), diff=Gv - Pv - float(logdet)))
    print(f"point {p}: G {Gv:.4f}  P {Pv:.4f}  log|det J| {logdet:.4f}  G - P - log|det J| {Gv - Pv - logdet:.6f}", flush=True)
    del J, cols
spread = max(r["diff"] for r in rows) - min(r["diff"] for r in rows)
print(f"spread of G - P - log|det J| over {len(rows)} points: {spread:.2e} (must be about 0; scale of G {abs(rows[0]['G']):.1e})", flush=True)
(OUT / f"fit_check_{SET:02d}_check.json").write_text(json.dumps(dict(rows=rows, spread=spread), indent=1))
