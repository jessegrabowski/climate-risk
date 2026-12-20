"""Reading of a simulated fit kept on disk (20 Dec 2026), under the "good enough" rules of 20 Dec: country mean log rates (the reported quantity) first, internal settings after.
Usage: read_fix.py TRACE_NAME SET [FIRST_WARMUP_DRAW]   (the last argument adds warm-up draws from that number on; for a look while the fit runs, never for the result)"""
import sys

import model_final as mf
import model_recur  # noqa: F401
import numpy as np
import simulate as sim
import zarr

name, i = sys.argv[1], int(sys.argv[2])
warm = int(sys.argv[3]) if len(sys.argv) > 3 else None
g = sim.geometry()
t, d, tr = sim.simulate(g, i)
true = tr["ll"] - mf.low_band_shift(g, tr["s_true"])
seen = np.flatnonzero(g["n_obs"] >= 1)
c, iso = g["c"][seen], [str(x) for x in g["isos"]]
true, npx = true[seen], np.bincount(g["ev_d"], g["ev_n"], len(g["c"]))[seen]
K = np.bincount(g["ev_d"], d["K_ev"], len(g["c"]))[seen]
st = zarr.open_group(str(sim.OUT / f"trace_{name}.zarr"), mode="r")
count = lambda grp: [int((np.asarray(st[grp]["n_steps"][j]) > 0).sum()) for j in range(4)]  # noqa: E731
nw, nk = count("warmup_sample_stats"), count("sample_stats")
print("warm-up draws", nw, "kept draws", nk)


def take(q):
    parts = []
    if warm is not None:
        parts.append(np.stack([np.asarray(st["warmup_posterior"][q][j, warm : min(nw)], "f8") for j in range(4)]))
    if min(nk):
        parts.append(np.stack([np.asarray(st["posterior"][q][j, : min(nk)], "f8") for j in range(4)]))
    return np.concatenate(parts, 1)


def diag(x):
    import arviz as az

    return float(az.rhat(x[None] if x.ndim == 1 else x)), float(az.ess(x))


def level(x, rh, es):
    """Rule 2: clean / usable / not read."""
    lo, hi = np.quantile(x, [0.055, 0.945])
    near = np.abs(np.median(x, 1) - np.median(x)).max() <= 0.25 * (hi - lo)
    return "clean" if rh <= 1.01 and es >= 400 else "usable, flagged" if rh <= 1.05 and es >= 100 and near else "NOT READ"


for grp in ("warmup_sample_stats", "sample_stats"):
    S, D = np.asarray(st[grp]["n_steps"]), np.asarray(st[grp]["diverging"])
    n = min(nw if grp[0] == "w" else nk)
    if n:
        print(grp, "steps, mean per 50 draws", [[int(S[j, a : a + 50].mean()) for a in range(0, n, 50)] for j in range(4)], "divergent", D[:, :n].sum(1).tolist(), "last at", [int(np.flatnonzero(x[:n]).max()) if x[:n].any() else None for x in D])
ll = take("log_lam_seen")
q = np.quantile(ll.reshape(-1, len(true)), [0.055, 0.945], 0)
inside = (q[0] <= true) & (true <= q[1])
er = ll.mean((0, 1)) - true
print("COUNTRY MEAN LOG RATE, posterior mean minus truth [89% range]")
E = {}
for k, nm in enumerate(iso):
    m = c == k
    if not m.any():
        continue
    x = ll[..., m].mean(-1) - true[m].mean()
    rh, es = diag(x)
    lo, hi = np.quantile(x, [0.055, 0.945])
    E[nm] = x.mean()
    band = "within 25%" if abs(x.mean()) <= 0.22 else "within 50%" if abs(x.mean()) <= 0.41 else "BEYOND 50%"
    low = m & (K <= 10)
    print(f"  {nm}: {x.mean():+.2f} [{lo:+.2f},{hi:+.2f}] truth inside {lo <= 0 <= hi}; {band}; r-hat {rh:.3f} ESS {es:.0f}: {level(x, rh, es)}; chains {x.mean(1).round(2).tolist()}; districts 0-10 px {er[low].mean() if low.any() else np.nan:+.2f}, >10 {er[m & (K > 10)].mean():+.2f}; district 89% ranges hold truth {inside[m].mean():.2f}")
print(f"  median country error {np.median(list(E.values())):+.2f}; districts covered {inside.mean():.2f}")
print("INTERNAL SETTINGS")
for nm in ("sigma", "noise", "rho", "ell", "err_size", "kappa"):
    x = take(nm)
    rh, es = diag(x)
    print(f"  {nm}: {x.mean():.3f} [{np.quantile(x, .055):.3f},{np.quantile(x, .945):.3f}] true {t.get(nm, np.nan):.3f}; r-hat {rh:.3f} ESS {es:.0f}")
sd, med, rs = take("rec_sd"), take("rec_median"), take("rec_share")
for k, nm in enumerate(iso):
    m = c == k
    if m.any():
        a = (rs[..., m] * npx[m]).sum(-1)
        print(f"  {nm}: spread {np.median(sd[..., k]):.2f} (r-hat {diag(np.log(sd[..., k]))[0]:.3f}), median level {np.median(med[..., k]):.2g}; recurring pixels {a.mean():.0f} [{np.quantile(a, .055):.0f},{np.quantile(a, .945):.0f}], true {(tr['rec_true'][seen][m] * npx[m]).sum():.0f}")
