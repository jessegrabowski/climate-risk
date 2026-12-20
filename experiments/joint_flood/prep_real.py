"""Step 3, first part (16 Dec 2026): lay out the real SEA flood records (prep_records.py, guard unchanged) and compare their size with simulated set 25,
to estimate the real fit's peak memory before it is launched. No model fit. Run through the scheduler as a check job:
pixi run python -u -I experiments/joint_flood/prep_real.py 27   (the number is ignored; the scheduler passes one)
Writes results/2026-12-13-joint-flood/sim/fit_check_27_real_prep.json (sizes only: counts of events and named units, no record content).
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

import prep_records
import simulate as sim

prep_records.main()
r = pickle.loads((prep_records.OUT / "records_sea.pkl").read_bytes())
g = sim.geometry()
assert list(r["isos"]) == list(g["isos"]), "country order differs between records and geometry"
assert r["K"].shape == g["views"].shape and len(r["K_ev"]) == len(g["ev_d"])
_, d25, _ = sim.simulate(g, 25)


def size(dd, counts):
    out = {}
    for name in ("flood", "tech"):
        named, rc = dd[name]
        out[name] = dict(events_named=len(named), named_units=int(sum(len(u) for u in named)), largest_union=int(max((len(u) for u in named), default=0)))
    out["years"] = int(counts.shape[1])
    out["country_counts"] = int(counts.sum())
    out["looks"] = len(dd["K_ev"])
    out["flooded_pixel_views"] = float(np.asarray(dd["K_ev"]).sum())
    out["di_provinces"] = len(dd["di"]["counts"])
    return out


res = dict(real=size(r, r["flood_counts"]) | dict(tech_country_counts=int(r["tech_counts"].sum())), set25=size(d25, d25["counts"]),
           note="sizes only; the model's arrays scale with districts, looks and error columns (identical, same geometry), plus named units (small)")
print(json.dumps(res, indent=1), flush=True)
(sim.OUT / "fit_check_27_real_prep.json").write_text(json.dumps(res, indent=1))

# 16 Dec: the per-draw storage count moved to stored_count.py (importing prep_records puts experiments/fine_flood on the path, whose coverage.py shadows the
# package numba needs)
