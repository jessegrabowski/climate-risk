"""model_final.py against model_wide.py: builds, finite density and gradient, speed. With err_size = 1 and the same shared error, the satellite part must be unchanged."""
import sys
import time

import numpy as np

sys.path.insert(0, "experiments/joint_flood")
import model_final as new
import simulate as sm

from pymc.blocking import DictToArrayBijection

g = sm.geometry()
t, d, tr = sm.simulate(g, int(sys.argv[1]))
t0 = time.time()
m = new.build(g, d, recording_field=True)
print("built", round(time.time() - t0), "s", m.shared, getattr(m, "rec_guide", None), flush=True)
fn = m.logp_dlogp_function(ravel_inputs=True)
fn.set_extra_values({})
x = DictToArrayBijection.map(m.initial_point())
rng = np.random.default_rng(0)
for s in (0, 0.1, 0.3):
    y = type(x)(x.data + s * rng.normal(size=len(x.data)), x.point_map_info)
    v = fn(y)
    print("jitter", s, "log density", float(v[0]), "gradient finite", bool(np.isfinite(v[1]).all()), flush=True)
t0 = time.time()
for _ in range(20):
    fn(x)
print("ms per gradient", round((time.time() - t0) * 50, 1))
