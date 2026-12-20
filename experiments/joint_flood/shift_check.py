"""Shift check, set 27 (16 Dec 2026, asked by the coordinator; prediction logged in cc-status.md before running).

At the simulated truth, move Thailand's log flood rate by +D in every district and its satellite error field by the amount that keeps each district's
expected satellite count unchanged. Then evaluate every term of model_final.build at the shifted point, as plain numpy, and print the change against D = 0.
Which term changes says what holds Thailand's level in place. No sampling, no real data. Run: pixi run python -I experiments/joint_flood/shift_check.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from scipy.special import gammaln

import model_final as mf
import simulate as sim

SET, ISO, SHIFTS = 27, "THA", (-0.6, -0.3, -0.1, 0.0, 0.1, 0.3, 0.6)
mf.WT_CAP = 0.85  # as model_cap85 / model_curve1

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
q = np.exp(-np.stack([g["Lb"][v] @ tr["s_true"][v] for v in range(len(tr["s_true"]))]))[g["unit"][seen]]
kappa = t["kappa"]

A, evar, wt, info = mf.shared_error(g, d["K_ev"])
print("shared error calibration:", {k2: info[k2] for k2 in ("shared", "single", "log_sd", "columns")}, flush=True)
# true error field in the model's own terms: log of the look-weighted average event size over each district's looks
m1 = mf.LAST_M1
lw = m1 / (1 + m1 * info["single"])
lw = lw / np.bincount(e_d, lw, n)[e_d]
err_true = np.log(np.maximum(np.bincount(ev, lw * tr["size_look"], len(seen)), 1e-12))
# its standard-normal coordinates (err = A e - 0.5 var at err_size 1), least squares per landmass block
blocks = []
for i, a in A:
    if a.shape[1]:
        e0, *_ = np.linalg.lstsq(a, err_true[i] + 0.5 * evar[i], rcond=None)
        blocks.append((i, a, e0))


def share_of(ll_seen):
    hit = Nrel * (1 - np.exp(-np.exp(ll_seen)[:, None] * q))
    return hit, hit.sum(1)


def satellite(log_share_err):
    logmu = np.log(g["ev_n"]) + log_share_err[ev]
    K = np.asarray(d["K_ev"], float)
    return (wt * (gammaln(K + kappa) - gammaln(kappa) + kappa * np.log(kappa) + K * logmu - (K + kappa) * np.log(kappa + np.exp(logmu)))).sum()


def curve(hit, share, bin_weight):
    pos = Ktot > 0
    w = Ks[pos] if bin_weight is None else np.minimum(bin_weight * g["n_obs"][seen], Ktot)[pos, None] * Ks[pos] / Ktot[pos, None]
    return (w * np.log(hit[pos] / share[pos, None] + 1e-12)).sum()


cm_mean = lambda v: np.bincount(c, v, g["C"])[c] / np.bincount(c, minlength=g["C"])[c]  # noqa: E731
ll0 = tr["ll"]
in_k = c == k
in_k_seen = in_k[seen]
_, share0 = share_of(ll0[seen])
rows = {}
for D in SHIFTS:
    ll = ll0 + D * in_k
    hit, share = share_of(ll[seen])
    delta = np.where(in_k_seen, np.log(share0) - np.log(share), 0.0)  # error moves so that share x exp(err) stays the same
    err = err_true + delta
    # error-field prior: standard-normal coordinates of the shifted field, and what part of the shift the field cannot carry (residual)
    quad, resid = 0.0, 0.0
    for i, a, e0 in blocks:
        e1, *_ = np.linalg.lstsq(a, err[i] + 0.5 * evar[i], rcond=None)
        quad += -0.5 * ((e1**2).sum() - (e0**2).sum())
        resid = max(resid, float(np.abs(a @ e1 - 0.5 * evar[i] - err[i]).max()))
    llc = ll - cm_mean(ll)
    rows[D] = dict(
        satellite=satellite(np.log(share) + err),
        curve_w20=curve(hit, share, 20.0),
        curve_w1=curve(hit, share, None),
        err_prior=quad,
        level_prior=-0.5 * ((tr["level"][k] + D - mf.L0) / mf.LSD) ** 2,
        llc_change=float(np.abs(llc - (ll0 - cm_mean(ll0))).max()),
        err_resid=resid,
        mean_delta=float(delta[in_k_seen].mean()),
    )
base = rows[0.0]
print(f"set {SET}, {ISO}: change in each log-density term against shift 0 (truth). Terms that enter only through llc (EM-DAT naming, technological placebo, "
      "recording field, DesInventar) or not through the rate at all (yearly counts) are unchanged when llc_change is 0.", flush=True)
for D, r in rows.items():
    print(f"shift {D:+.1f}: " + "  ".join(f"{key} {r[key] - base[key]:+.3f}" for key in ("satellite", "curve_w20", "curve_w1", "err_prior", "level_prior"))
          + f"  | llc_change {r['llc_change']:.1e}  mean err shift {r['mean_delta']:+.3f}  field residual {r['err_resid']:.1e}", flush=True)


# Part 2 (added after part 1's result): the same shifts, but Thailand's terrain-curve slopes (its landmass unit, 11 height segments) are re-fitted at each
# shift, maximising split + error-field prior + slope prior (log slope ~ Normal(log 0.7, 0.75), the model's prior after its hierarchy). Shows whether the split
# pins the level by itself or only with the slopes held at the truth.
from scipy.optimize import minimize

u_k = int(np.unique(g["unit"][seen][in_k_seen])[0])
assert (g["unit"][seen] == u_k).sum() == in_k_seen.sum(), "Thailand's unit holds other districts"
j = np.flatnonzero(in_k_seen)
Lk, Nk, Ksk, Kt, nobs = g["Lb"][u_k].astype(float), Nrel[j], Ks[j], Ktot[j], g["n_obs"][seen][j]
blk = [(i, a, e0) for i, a, e0 in blocks if np.isin(j, i).all()][0]
bi, ba, be0 = blk
pin = np.linalg.pinv(ba)
loc = np.searchsorted(bi, j)
s_true = np.log(tr["s_true"][u_k])


def local(Dlt, logs, bw):
    qk = np.exp(-(Lk @ np.exp(logs)))
    hit = Nk * (1 - np.exp(-np.exp(ll0[seen][j] + Dlt)[:, None] * qk))
    sh = hit.sum(1)
    pos = Kt > 0
    w = Ksk[pos] if bw is None else np.minimum(bw * nobs, Kt)[pos, None] * Ksk[pos] / Kt[pos, None]
    cur = (w * np.log(hit[pos] / sh[pos, None] + 1e-12)).sum()
    e = err_true[bi].copy()
    e[loc] += np.log(share0[j]) - np.log(sh)
    e1 = pin @ (e + 0.5 * evar[bi])
    prior_s = -0.5 * (((logs - np.log(0.7)) / 0.75) ** 2).sum()
    return cur, -0.5 * ((e1**2).sum() - (be0**2).sum()), prior_s


for bw, name in ((20.0, "weight 20"), (None, "weight 1")):
    out = []
    for D in SHIFTS:
        f = lambda x: -sum(local(D, x, bw))  # noqa: E731, B023
        r = minimize(f, s_true, method="L-BFGS-B")
        out.append((D, -r.fun, local(D, r.x, bw), float(np.abs(r.x - s_true).max())))
    top = max(o[1] for o in out)
    print(f"part 2, {name}: best (split + error prior + slope prior) with Thailand's slopes refitted, relative to the best shift", flush=True)
    for D, val, (cur, ep, ps), dmax in out:
        print(f"  shift {D:+.1f}: total {val - top:+.3f}  (split {cur:.1f}, error prior {ep:+.3f}, slope prior {ps:+.3f})  largest log-slope move {dmax:.2f}", flush=True)
