"""Step 3 (16 Dec 2026): fit the joint flood model to the REAL SEA records (prep_records.py output), with the structure chosen in the Step 2 report.

Same build and sampler settings as the simulated fits (nutpie, 4 chains, target_accept 0.9), with 500 warm-up + 1,500 draws per chain (Jan, 16 Dec) and draws written to disk. The technological
placebo is inside the same fit (its own naming term, recording covariates and rate loading alpha_tech), so flood and placebo scores come from one posterior.
Stored for carrying draws through: all draws of log_lam (float32), each country's mean log rate over seen districts, 100 draws of every free parameter,
and each named event's log score per draw (flood and placebo) for PSIS-LOO. No figures, nothing for git (results/ is ignored).
Run through the scheduler as a check job: pixi run python -u -I experiments/joint_flood/fit_real.py 27 [--model model_cap85]
"""

import argparse
import importlib
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np

import rec_field
import simulate as sim

ap = argparse.ArgumentParser()
ap.add_argument("set", nargs="?", default="27", help="ignored: the scheduler passes a number")
ap.add_argument("--model", default="model_cap85")
ap.add_argument("--draws", type=int, default=1500)  # Jan, 16 Dec: longer chains
ap.add_argument("--tune", type=int, default=500)
ap.add_argument("--lean", action="store_true", help="storage only: do not store log_lam_seen (a copy of log_lam), e_rate and e_gap (carried by log_lam) or z (rebuilt from e_z); the model and its density are unchanged")
ap.add_argument("--rec-start", action="store_true", help="20 Dec: starting values of the recurring terms from the looks (rec_start.py), as in the simulated fits; same model")
ap.add_argument("--keep-warmup", action="store_true", help="20 Dec: storage only: warm-up draws also written to the store, as in the simulated fits, so progress can be read while it runs; the result uses kept draws only")
ap.add_argument("--prep-only", action="store_true", help="20 Dec: build, print the calibration and stop; no sampling")
a = ap.parse_args()
tag = a.model.split("_", 1)[1]
REAL = Path("results/2026-12-13-joint-flood/real")
REAL.mkdir(parents=True, exist_ok=True)
rec_field.SAVE_NAMED = True

r = pickle.loads(Path("data/processed/joint_flood/records_sea.pkl").read_bytes())
g = sim.geometry()
assert list(r["isos"]) == list(g["isos"])
d = dict(K=r["K"], K_ev=r["K_ev"], flood=r["flood"], tech=r["tech"], counts=r["flood_counts"], income=r["income"], di=r["di"])
print("real records:", {k: len(d[k][0]) for k in ("flood", "tech")}, "named events; years", d["counts"].shape[1], flush=True)
use_tech = len(d["tech"][0]) > 0  # 16 Dec (Jan, through the coordinator): no placed technological events, so the placed technological term is left out; the placebo is the wrong-map test instead
m = importlib.import_module(a.model).build(g, d, recording_field=True, use_tech=use_tech)
print("shared error:", {k: v for k, v in m.shared.items() if k != "calib"}, "| centred countries", getattr(m, "rec_centred", None), flush=True)
if a.prep_only:
    sys.exit()
t0 = time.time()
LEAN_DROP = ("log_lam_seen", "e_rate", "e_gap", "z")
names = [v.name for v in m.free_RVs + m.deterministics if not (a.lean and v.name in LEAN_DROP)]
import shutil  # noqa: E402

import nutpie  # noqa: E402

# 16 Dec: draws written to disk (nutpie zarr store) and nutpie called directly, as in zarr_test.py (same draws as in memory, much lower peak). Storage only: same model,
# 4 chains, target_accept 0.9, seed 1, warm-up draws not kept. Through pm.sample the disk-backed trace fails in PyMC's wrapper, hence the direct call.
store_dir = (REAL / f"trace_{tag}.zarr").resolve()
shutil.rmtree(store_dir, ignore_errors=True)
store_dir.mkdir(parents=True)
compiled = nutpie.compile_pymc_model(m, backend="numba", var_names=names)
if a.rec_start:
    import model_final as mfin
    import rec_start

    sn_ = np.flatnonzero(g["n_obs"] >= 1)
    compiled = rec_start.with_starts(compiled, m, g, d, mfin.mixed_centred(g, d, sn_), sn_, seed=1)[0]
stop = sim.release_memory()
f = nutpie.sample(compiled, chains=4, cores=4, tune=a.tune, draws=a.draws, seed=1, target_accept=0.9, save_warmup=a.keep_warmup, progress_bar=False,
                  zarr_store=nutpie.zarr_store.LocalStore(str(store_dir)))
stop.set()
sec = round(time.time() - t0)
print("sampled in", sec, "s; draws on disk at", store_dir, flush=True)
ps = sim.dataset(f)
import arviz as az  # noqa: E402

keep = [k for k in ps.data_vars if k not in ("log_lam", "log_lam_seen", "z", "z_rec", "log_s", "lik_flood", "lik_tech") and not k.startswith("e_")]  # as simulate.recovery
keep_e = [k for k in ps.data_vars if k.startswith("e_")]  # standard normals: reported apart, the all-parameters rule covers them too  # as simulate.recovery
summ = az.summary(ps, var_names=keep, kind="diagnostics")
lam = az.summary(ps, var_names=["log_lam"], kind="diagnostics")
rest = az.summary(ps, var_names=keep_e + [k for k in ("log_s", "z_rec", "z") if k in ps], kind="diagnostics")  # every other stored parameter (the reading rule covers all)
maps = az.summary(ps, var_names=["s"], kind="diagnostics")  # map terms besides the rates: the terrain curve
div = int(f.sample_stats["diverging"].sum())
out = dict(model=a.model, tune=a.tune, lean=a.lean, floods_named=len(d["flood"][0]), tech_named=len(d["tech"][0]), use_tech=use_tech, store=str(store_dir), years=int(d["counts"].shape[1]), seconds=sec, draws=a.draws, divergences=div,
           max_rhat=float(summ["r_hat"].max()), worst=str(summ["r_hat"].idxmax()), min_ess=float(summ["ess_bulk"].min()),
           rhat_lam=float(lam["r_hat"].max()), rhat_lam_99=float(lam["r_hat"].quantile(0.99)), share_lam_above_101=float((lam["r_hat"] > 1.01).mean()),
           min_ess_lam=float(lam["ess_bulk"].min()), max_rhat_rest=float(rest["r_hat"].max()), worst_rest=str(rest["r_hat"].idxmax()), min_ess_rest=float(rest["ess_bulk"].min()),
           max_rhat_s=float(maps["r_hat"].max()), min_ess_s=float(maps["ess_bulk"].min()), shared_error=getattr(m, "shared", None))
sn = g["n_obs"] >= 1
lld = ps["log_lam"].values.reshape(-1, len(sn)).astype("f4")
cm = np.stack([lld[:, sn & (g["c"] == k)].mean(1) if (sn & (g["c"] == k)).any() else np.full(len(lld), np.nan, "f4") for k in range(g["C"])])
np.savez_compressed(REAL / f"lam_{tag}.npz", log_lam=lld, cmean=cm, isos=g["isos"])
np.savez_compressed(REAL / f"lik_{tag}.npz", **{k: ps[k].values.astype("f4") for k in ("lik_flood", "lik_tech") if k in ps})
pick = lambda k: ps[k].values.reshape(-1, *ps[k].shape[2:])[:: max(1, ps[k].shape[0] * ps[k].shape[1] // 100)][:100]  # noqa: E731
keys = [v.name for v in m.free_RVs] + ["s", "kappa", "level", "beta", "z", "z_rec"]
np.savez_compressed(REAL / f"post_{tag}.npz", **{k: pick(k) for k in dict.fromkeys(keys) if k in ps})
np.savez_compressed(REAL / f"draws_{tag}.npz", **{k: ps[k].values for k in ps.data_vars if ps[k].ndim == 2})
summ.to_csv(REAL / f"diag_{tag}.csv")
(REAL / f"fit_{tag}.json").write_text(json.dumps(out, indent=1, default=str))
(sim.OUT / f"fit_check_27_real_{tag}.json").write_text(json.dumps(out, indent=1, default=str))  # the scheduler's done marker
print(json.dumps(out, default=str), flush=True)
