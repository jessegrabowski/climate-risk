"""Collect the simulated fits: recovery, coverage and convergence per set and structure. Usage: python sim_summary.py"""
import glob
import json
import pandas as pd
L = "results/2026-12-13-joint-flood/sim/"
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
f = pd.DataFrame([json.load(open(p)) for s in ("field", "covs") for p in sorted(glob.glob(f"{L}fit_{s}_??.json"))])
par = pd.concat([pd.read_csv(p) for s in ("field", "covs") for p in sorted(glob.glob(f"{L}par_{s}_??.csv"))])
f["group"] = f.pattern.where(f.pattern != "spread", "spread, " + (f.set % 2).map({0: "smooth recording", 1: "none"}))
cols = ["cover_seen", "cover_gap", "cor_seen", "cor_gap", "cor_gap_features_only", "width_seen", "width_gap", "rec_cover", "rec_cor", "leak"]
print(f.groupby(["group", "structure"])[cols].mean().round(3).assign(n=f.groupby(["group", "structure"]).size()).to_string())
print(f.sort_values(["structure", "set"])[["set", "structure", "cover_seen", "cover_gap", "rec_cover", "leak", "rhat_lam", "rhat_lam_99", "share_lam_above_101", "min_ess_lam", "max_rhat_key", "worst_key", "min_ess_key", "max_rhat", "worst", "divergences", "seconds"]].round(3).to_string(index=False))
par["group"] = par.pattern
par = par[~((par.parameter == "sigma_rec") & (par.true == 0))]
par["err"] = par["median"] - par.true
par["name"] = par.parameter + par["index"].astype(str)
for what in ("inside", "err"):
    print(what, "\n", par.pivot_table(index="name", columns=["structure", "group"], values=what, aggfunc="mean").astype(float).round(2).to_string())
