"""Numbers stored per draw (16 Dec 2026), for the real fit's memory estimate: the model is built (not compiled for sampling, not sampled) on the real
records (records_sea.pkl, already laid out by prep_records.py) and on simulated set 25, and every free parameter and Deterministic is sized.
Kept apart from prep_real.py: importing prep_records puts experiments/fine_flood on the path, and its coverage.py shadows the package numba needs.
Run: pixi run python -u -I experiments/joint_flood/stored_count.py 27
"""
import gc
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

import model_cap85
import rec_field
import simulate as sim

r = pickle.loads(Path("data/processed/joint_flood/records_sea.pkl").read_bytes())
g = sim.geometry()
_, d25, _ = sim.simulate(g, 25)


def stored(dd, save_named):
    rec_field.SAVE_NAMED = save_named
    m = model_cap85.build(g, dd, recording_field=True, use_tech=len(dd["tech"][0]) > 0)
    ip = m.initial_point()
    sizes = {v.name: int(np.prod(ip[m.rvs_to_values[v].name].shape)) for v in m.free_RVs}
    sizes |= {v.name: int(np.prod(v.shape.eval())) for v in m.deterministics}
    del m
    gc.collect()
    return sizes


d_real = dict(K=r["K"], K_ev=r["K_ev"], flood=r["flood"], tech=r["tech"], counts=r["flood_counts"], income=r["income"], di=r["di"])
res = dict(real=stored(d_real, True), set25=stored(d25, False))
for k, v in res.items():
    print(k, "numbers stored per draw:", sum(v.values()), {n: s for n, s in v.items() if s > 100}, flush=True)
(sim.OUT / "fit_check_27_count.json").write_text(json.dumps(res, indent=1))
