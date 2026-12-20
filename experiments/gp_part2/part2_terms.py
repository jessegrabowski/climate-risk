"""Part 2 diagnostic: do the field f_d and the independent district residual compete? Posterior correlations from the full-data field fit (planned 1000+1000)."""
import sys
import numpy as np
import xarray as xr
sys.path.insert(0, "experiments/gp_part2")
import hier_fit as hf

z = hf.load()
post = xr.open_dataset(hf.POST / "field_posterior.nc")
parts = hf.build_model(z, True, z["has"])[1]
a, mu, s, tau = hf.intercept_draws(z, post, parts, True, 400)
ch = post.stack(sample=("chain", "draw"))
take = np.linspace(0, ch.sizes["sample"] - 1, 400).astype(int)
alpha, beta = ch["alpha"].values[:, take], ch["beta"].values[:, take]
f = mu - alpha[z["cidx"]] - z["F"] @ beta
r = a - mu
h = z["has"]
cors = [np.corrcoef(f[h, i], r[h, i])[0, 1] for i in range(400)]
print("per-draw correlation across districts with footprints, f_d vs residual r_d: median %.2f (89%% %.2f to %.2f)" % (np.median(cors), *np.quantile(cors, [0.055, 0.945])))
print("sd across districts with footprints (median over draws): field %.2f, residual %.2f" % (np.median(f[h].std(0)), np.median(r[h].std(0))))
sig, ell, t = ch["sigma_f"].values[take], ch["ell"].values[take], ch["tau"].values[take]
print("posterior corr sigma_f~tau %.2f, sigma_f~ell %.2f, ell~tau %.2f" % (np.corrcoef(sig, t)[0, 1], np.corrcoef(sig, ell)[0, 1], np.corrcoef(ell, t)[0, 1]))
nf = xr.open_dataset(hf.POST / "nofield_posterior.nc")
print("tau: no field %.2f, with field %.2f; sigma_f %.2f, ell %.2f" % (float(nf["tau"].mean()), float(post["tau"].mean()), float(post["sigma_f"].mean()), float(post["ell"].mean())))
idx = np.flatnonzero(h)[::5]
pc = np.array([np.corrcoef(f[i], r[i])[0, 1] for i in idx])
print("per-district correlation over draws of f_d and r_d (every 5th district with footprints): median %.2f, 10%%-90%% %.2f to %.2f" % (np.median(pc), *np.quantile(pc, [0.1, 0.9])))
print("share of variance of a_d across districts with footprints from the field: %.2f" % (np.median(f[h].var(0) / a[h].var(0))))
