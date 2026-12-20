"""Set 27 (16 Dec 2026): per country, realised log mean event size against the fit's country error, for the original event sizes and size seeds 1 and 2
(copy of a scratch script, size_seed.py, so it can run through the scheduler). Also the slope and correlation over all country x seed pairs.
Run: pixi run python -u -I experiments/joint_flood/seed_check.py 27"""
import json
import sys

sys.path.insert(0, "experiments/joint_flood")
import numpy as np
import simulate as sim

R = "results/2026-12-13-joint-flood/sim/"
g = sim.geometry(); seen = g["n_obs"] >= 1; dd = g["ev_d"]
pairs = []
for seed, tag in [(None, "curve1"), (1, "cap85_ev1"), (2, "cap85_ev2")]:
    z = np.load(R + f"rate_field_27_{tag}.npz")
    sim.SIZE_SEED = seed; t, d, tr = sim.simulate(g, 27)
    out = []
    for j, iso in enumerate(g["isos"]):
        m = seen & (g["iso"] == iso); lk = m[dd]
        if m.sum() < 40: continue
        ms = float(np.log((tr["size_look"][lk] * g["ev_n"][lk]).sum() / g["ev_n"][lk].sum()))
        err = float(np.median(z["cmean"][j]) - z["ctrue"][j])
        pairs.append(dict(seed=seed, iso=str(iso), size=ms, err=err))
        out.append(f"{iso} size {ms:+.2f} err {err:+.2f}")
    print(seed, tag, "; ".join(out), flush=True)
    del t, d, tr
x = np.array([p["size"] for p in pairs]); y = np.array([p["err"] for p in pairs])
b, a0 = np.polyfit(x, y, 1)
res = dict(pairs=pairs, slope=float(b), intercept=float(a0), cor=float(np.corrcoef(x, y)[0, 1]), n=len(pairs))
print(f"over {len(pairs)} country x seed pairs: slope {b:.2f}, intercept {a0:+.2f}, correlation {res['cor']:.2f}", flush=True)
open(R + "fit_check_27_check_all.json", "w").write(json.dumps(res, indent=1))
