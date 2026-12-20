"""Pattern check, set 27 (16 Dec 2026; proposal and prediction in cc-status.md before running). Why does the fitted district pattern sit high in low-rate districts?

From the 100 saved draws of field_27_curve1save, rebuild each draw's rate prediction before district noise (pred_all: country level + covariates + smooth field)
with the model's own graph (no sampling). Per country and true-rate fifth of seen districts, split the error of the posterior median log rate into
  pull = median(log rate) - median(pred_all)   (what the district's own data move it by, away from the prediction)
  prediction error = median(pred_all) - truth.
Check first: the rebuilt log rate equals the saved one. Run: pixi run python -u -I experiments/joint_flood/pattern_check.py 27
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pytensor

import model_curve1save as mod
import model_final as mf
import simulate as sim

SET = int(sys.argv[1]) if len(sys.argv) > 1 else 27
OUT = Path("results/2026-12-13-joint-flood/sim")
mf.SAVE_PARTS = True  # adds the Deterministic pred_all to the graph; the density is unchanged
post = dict(np.load(OUT / f"post_field_{SET:02d}_curve1save.npz"))
truth = np.load(OUT / f"rate_field_{SET:02d}_curve1save.npz")["true"]
g = sim.geometry()
t, d, tr = sim.simulate(g, SET)
assert np.allclose(tr["ll"], truth)
m = mod.build(g, d, recording_field=True)
missing = [v.name for v in m.free_RVs if v.name not in post]
assert not missing, f"free parameters not saved: {missing}"
f = pytensor.function(m.value_vars, m.replace_rvs_by_values([m["pred_all"], m["log_lam"]]), on_unused_input="ignore")


def value_of(rv, x):
    tf = m.rvs_to_transforms.get(rv)
    if tf is None:
        return x
    return np.asarray(tf.forward(pytensor.tensor.as_tensor(x), *rv.owner.inputs).eval())


rvs = {m.rvs_to_values[rv].name: rv for rv in m.free_RVs}
P, L = [], []
for r in range(len(post["log_lam"])):
    pr, ll = f(*[value_of(rvs[v.name], post[rvs[v.name].name][r]) for v in m.value_vars])
    P.append(pr), L.append(ll)
P, L = np.array(P), np.array(L)
gap = float(np.abs(L - post["log_lam"]).max())
print(f"rebuilt log rate against saved: largest difference {gap:.2e}", flush=True)
seen = g["n_obs"] >= 1
rows = {}
for iso in ("THA", "VNM", "PHL", "IDN", "KHM", "LAO", "MMR", "MYS"):
    msk = seen & (g["c"] == list(g["isos"]).index(iso))
    if msk.sum() < 40:
        continue
    tru, lmed, pmed = truth[msk], np.median(L[:, msk], 0), np.median(P[:, msk], 0)
    b = np.digitize(tru, np.quantile(tru, [0.2, 0.4, 0.6, 0.8]))
    rows[iso] = {f"fifth{i + 1}": dict(error=float((lmed - tru)[b == i].mean()), pull=float((lmed - pmed)[b == i].mean()), pred_error=float((pmed - tru)[b == i].mean())) for i in range(5)}
    print(iso, "by true-rate fifth (low to high): error = pull + prediction error |", "  ".join(f"{v['error']:+.2f} = {v['pull']:+.2f} {v['pred_error']:+.2f}" for v in rows[iso].values()), flush=True)
(OUT / f"fit_check_{SET:02d}_check_pattern.json").write_text(json.dumps(dict(rebuild_gap=gap, rows=rows), indent=1))
