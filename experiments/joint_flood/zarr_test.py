"""Zarr storage test (16 Dec 2026, approved by the coordinator): does writing the draws to disk (nutpie's zarr_store) give the same draws as holding them in
memory, and a lower peak? Storage only: same model, same seed, same sampler settings; only where the draws are kept differs.
A small model with many stored numbers per draw (20,000 normals with a shared scale, plus a 20,000-long Deterministic), 4 chains x (300 warm-up + 1,000 draws):
about 1.3 GB of draws if held in memory. Run through the scheduler, one process per mode (the cgroup peak is per process):
  pixi run python -u -I experiments/joint_flood/zarr_test.py 0    (in memory)
  pixi run python -u -I experiments/joint_flood/zarr_test.py 1    (on disk)
Each run saves a fixed subset of draws; the second run compares them with the first.
"""

import json
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import nutpie
import pymc as pm

MODE = int(sys.argv[1])
OUT = Path("results/2026-12-13-joint-flood/sim/zarr_test")
OUT.mkdir(parents=True, exist_ok=True)
N = 20_000
rng = np.random.default_rng(0)
y = rng.normal(0.0, 1.5, N)
with pm.Model() as m:
    sd = pm.HalfNormal("sd", 2.0)
    x = pm.Normal("x", 0.0, sd, shape=N)
    pm.Deterministic("x2", 2.0 * x)
    pm.Normal("obs", x, 1.0, observed=y)
kw = {}
if MODE == 1:
    store_dir = OUT / "trace.zarr"
    shutil.rmtree(store_dir, ignore_errors=True)
    store_dir.mkdir(parents=True)
    kw["zarr_store"] = nutpie.zarr_store.LocalStore(str(store_dir.resolve()))
t0 = time.time()
# nutpie called directly in both modes (16 Dec 14:38: through pm.sample the disk run fails after sampling, in PyMC's patch_nutpie_idata, which reads an
# attribute the zarr-backed trace does not carry). Same compiled model, seed and settings in both modes; warm-up draws not kept, as pm.sample does.
compiled = nutpie.compile_pymc_model(m, backend="numba")
f = nutpie.sample(compiled, chains=4, cores=4, tune=300, draws=1000, seed=7, save_warmup=False, progress_bar=False, **kw)
sec = round(time.time() - t0)
peak_after_sampling = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
post = f.posterior.to_dataset() if hasattr(f.posterior, "to_dataset") else f.posterior
pick = dict(sd=post["sd"].values, x=post["x"].values[:, :, ::997], x2=post["x2"].values[:, :, ::997])
np.savez(OUT / f"pick_{MODE}.npz", **pick)
res = dict(mode="disk" if MODE else "memory", seconds=sec, peak_mb_after_sampling=round(peak_after_sampling), peak_mb_final=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
           shape_x=list(post["x"].shape), divergences=int(f.sample_stats["diverging"].sum()), x2_is_2x=bool(np.allclose(pick["x2"], 2 * pick["x"])))
if MODE == 1 and (OUT / "pick_0.npz").exists():
    a = np.load(OUT / "pick_0.npz")
    res["max_abs_diff_vs_memory"] = {k: float(np.abs(a[k] - pick[k]).max()) for k in pick}
    res["identical"] = all(np.array_equal(a[k], pick[k]) for k in pick)
print(json.dumps(res), flush=True)
(Path("results/2026-12-13-joint-flood/sim") / f"fit_check_{MODE:02d}_test_{'disk' if MODE else 'mem'}.json").write_text(json.dumps(res, indent=1))
