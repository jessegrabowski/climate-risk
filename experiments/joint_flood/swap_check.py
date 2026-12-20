"""Swap-back test, set 27 (16 Dec 2026, asked by the coordinator; design and predictions logged in cc-status.md before running).

Why does the fit put Thailand's flood rate +0.28 above the truth? Only Thailand's satellite and height-split terms change when its level moves (shift_check.py).
For a Thailand shift D (from the true Thailand mean) this finds the best satellite-error coordinates exactly and reports the D that maximises
satellite + split + error prior, holding the district pattern, Thailand's 11 terrain slopes, kappa and err_size fixed. Each of these is taken from
posterior draws of field_27_curve1save, then set back to the truth one at a time. Also: the leftover size part (true error minus what the model's error
columns can carry) added as a fixed offset. No sampling, no real data. Run: pixi run python -u -I experiments/joint_flood/swap_check.py 27
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from scipy.optimize import minimize

import model_final as mf
import simulate as sim

SET, ISO = int(sys.argv[1]) if len(sys.argv) > 1 else 27, "THA"
mf.WT_CAP = 0.85  # as model_curve1save
OUT = Path("results/2026-12-13-joint-flood/sim")
post = np.load(OUT / f"post_field_{SET:02d}_curve1save.npz")
GRID = np.round(np.arange(-0.3, 0.701, 0.1), 2)
DRAWS = np.arange(0, 100, 5)

g = sim.geometry()
t, d, tr = sim.simulate(g, SET)
c, n = g["c"], len(g["c"])
k = list(g["isos"]).index(ISO)
seen = np.flatnonzero(g["n_obs"] >= 1)
back = np.full(n, -1)
back[seen] = np.arange(len(seen))
e_d = g["ev_d"]
ev = back[e_d]
N = g["views"][seen].astype(float)
Ks = d["K"][seen].astype(float)
Ktot = Ks.sum(1)
Nrel = N / N.sum(1, keepdims=True)
units = np.unique(g["unit"][seen])

A, evar, wt, info = mf.shared_error(g, d["K_ev"])
m1 = mf.LAST_M1
lw = m1 / (1 + m1 * info["single"])
lw = lw / np.bincount(e_d, lw, n)[e_d]
err_true = np.log(np.maximum(np.bincount(ev, lw * tr["size_look"], len(seen)), 1e-12))

in_k_seen = c[seen] == k
j = np.flatnonzero(in_k_seen)
u_k = int(np.unique(g["unit"][seen][j])[0])
assert (g["unit"][seen] == u_k).sum() == len(j), "Thailand's unit holds other districts"
at, blk = 0, None
for i, a in A:
    if a.shape[1] and np.array_equal(np.sort(i), j):
        blk = (np.asarray(i), a, at)
    at += a.shape[1]
assert blk is not None, "no error block that is exactly Thailand"
bi, ba, col0 = blk
ncol = ba.shape[1]
loc_j = np.searchsorted(bi, j) if np.all(np.diff(bi) > 0) else np.array([int(np.flatnonzero(bi == x)[0]) for x in j])
order = np.empty(len(j), int)
order[loc_j] = np.arange(len(j))  # block position -> position in j
evk = np.flatnonzero(in_k_seen[ev])
ev_pos = loc_j[np.searchsorted(j, ev[evk])]  # each Thailand look -> its district's position in the block
Kev = np.asarray(d["K_ev"], float)[evk]
wk = np.asarray(wt, float)[evk] if np.ndim(wt) else np.full(len(evk), float(wt))
lnev = np.log(g["ev_n"])[evk]
vb = evar[bi]
e0, *_ = np.linalg.lstsq(ba, err_true[bi] + 0.5 * vb, rcond=None)
leftover = err_true[bi] - (ba @ e0 - 0.5 * vb)
Lk = g["Lb"][u_k].astype(float)
Nk, Ksk, Kt = Nrel[j], Ks[j], Ktot[j]
mu_true = tr["ll"][seen][j].mean()
pos = Kt > 0
print(f"Thailand: {len(j)} seen districts, {len(evk)} looks, {ncol} error columns; leftover SD {leftover.std():.3f}; true mean log rate {mu_true:.3f}", flush=True)


def split_and_share(ll_j, s_k):
    qk = np.exp(-(Lk @ s_k))
    hit = Nk * (1 - np.exp(-np.exp(ll_j)[:, None] * qk))
    sh = hit.sum(1)
    return (Ksk[pos] * np.log(hit[pos] / sh[pos, None] + 1e-12)).sum(), np.log(sh)  # weight 1 per flooded pixel, as model_curve1


def best_err(logshare_blk, kappa, size, offset, e_start):
    """max over e of satellite + error prior -0.5|e|^2, exact (concave in e). Returns value and e."""
    fixed = lnev + logshare_blk[ev_pos] + offset[ev_pos] - 0.5 * size**2 * vb[ev_pos]

    def f(e):
        logmu = fixed + size * (ba @ e)[ev_pos]
        mu = np.exp(logmu)
        val = (wk * (Kev * logmu - (Kev + kappa) * np.log(kappa + mu))).sum() - 0.5 * e @ e
        gd = np.bincount(ev_pos, wk * (Kev - (Kev + kappa) * mu / (kappa + mu)), len(bi))
        return -val, -(size * (ba.T @ gd) - e)

    r = minimize(f, e_start, jac=True, method="L-BFGS-B", options=dict(maxiter=2000, gtol=1e-7))
    return -r.fun, r.x


def profile(pattern, s_k, kappa, size, offset, e_start):
    vals, e = [], e_start
    for D in GRID:
        split, logsh = split_and_share(mu_true + D + pattern, s_k)
        v, e = best_err(logsh[order], kappa, size, offset, e)
        vals.append(split + v)
    vals = np.array(vals)
    m = int(np.argmax(vals))
    if 0 < m < len(GRID) - 1:  # parabola through the best grid point and its neighbours
        y0, y1, y2 = vals[m - 1 : m + 2]
        best = GRID[m] + 0.1 * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    else:
        best = GRID[m]
    return float(best), vals - vals.max()


truth = dict(pattern=tr["ll"][seen][j] - mu_true, s=tr["s_true"][u_k], kappa=float(t["kappa"]), size=1.0)
zero = np.zeros(len(bi))
rows = {}
for name, sw, off in (("a all posterior", None, False), ("b pattern true", "pattern", False), ("c slopes true", "s", False), ("d kappa true", "kappa", False),
                      ("e err_size 1", "size", False), ("f posterior + leftover", None, True)):
    out = []
    for r in DRAWS:
        llp = post["log_lam"][r][seen][j]
        cur = dict(pattern=llp - llp.mean(), s=post["s"][r][int(np.flatnonzero(units == u_k)[0])], kappa=float(post["kappa"][r]), size=float(post["err_size"][r]))
        if sw:
            cur[sw] = truth[sw]
        best, _ = profile(cur["pattern"], cur["s"], cur["kappa"], cur["size"], leftover if off else zero, post["e_err"][r][col0 : col0 + ncol].copy())
        out.append(dict(draw=int(r), best=best, actual=float(llp.mean() - mu_true)))
    b = np.array([o["best"] for o in out])
    rows[name] = dict(mean=float(b.mean()), sd=float(b.std()), actual_mean=float(np.mean([o["actual"] for o in out])), draws=out)
    print(f"{name}: best Thailand shift {b.mean():+.3f} (SD over {len(b)} draws {b.std():.3f}); the draws' own shift {rows[name]['actual_mean']:+.3f}", flush=True)
for name, off in (("g all truth + leftover", True), ("h all truth, no leftover", False)):
    best, vals = profile(truth["pattern"], truth["s"], truth["kappa"], truth["size"], leftover if off else zero, e0.copy())
    rows[name] = dict(mean=best, profile=dict(zip(map(float, GRID), map(float, vals))))
    print(f"{name}: best Thailand shift {best:+.3f}; profile " + " ".join(f"{D:+.1f}:{v:.1f}" for D, v in zip(GRID, vals)), flush=True)
(OUT / f"fit_check_{SET:02d}_check_swap.json").write_text(json.dumps(dict(rows=rows, grid=GRID.tolist(), leftover_sd=float(leftover.std())), indent=1))
