"""Step 2: simulate data with known parameters on the real South-East Asian districts, refit, and check recovery. No real flood record is used.

Sets 0-15 "spread": parameters drawn at random; half with a smooth recording field, half without. Sets 16-19 "cities": naming is boosted strongly within reach of
each country's biggest cities, in a shape the recording covariates do not contain. Sets 20-21 "clustered" (stress test, beyond the 20): one satellite event floods
neighbouring districts together, which the model assumes does not happen. Sets 22-23: set 21 again (same parameters and districts), but event sizes are
log-normal instead of gamma: 22 with the same variance as in set 21, 23 heavier-tailed (log SD 1.8). Sets 24-26 "real-like" (see REAL): spread, reach, flood level and
event counts as reported by earlier real-data work, which sets 0-23 do not reach; the smooth field is drawn exactly, not from the model's own sine functions.
Event sizes follow the satellite summaries of 14 Dec (sat_summaries.py): single-look spread 5.33, shared within an event 4.6, of which 3.1 over the whole landmass.
25 the reported point; 24 a milder one (spread 1.8, reach 0.3, shared part at the low end of its range: 2.2 over about 300 km); 26 beyond it (spread 3.0, reach 0.14),
with naming concentrated in cities. 27 (added 15 Dec): set 25 with the same flood rates but a larger satellite error, shared size 6.2 and single-look spread 6.8; the corrected real
values are 5.0 (about 4.1 to 6.2) and 5.7 (sat_corrected.py). 31 (20 Dec, rule 4): set 29 with log-normal instead of gamma event sizes, same variance and normal scores (see LOGN_SETS). Events name a centre plus nearby units, at district or province level.
Each set is fitted under two structures: "field" (recording covariates + recording field shared with technological events) and "covs" (covariates only).
Usage: pixi run python -I experiments/joint_flood/simulate.py SET STRUCTURE [--draws N]      Output: results/2026-12-13-joint-flood/sim/
"""

import argparse
import importlib
import json
import sys
import time

from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

from scipy.stats import gamma as gamma_dist
from scipy.stats import norm

sys.path.insert(0, "experiments/joint_flood")
import model as jm

OUT = Path("results/2026-12-13-joint-flood/sim")
GEO = Path("data/processed/joint_flood/geometry_sea.npz")
SETS = 20
# Reported before this task (no flood record read here). sigma, rho, ell: 10 Dec Part 2 hierarchy, 17 countries, not converged (field 1.84, district residual 1.64, reach 0.17).
# share: flooded share of a landmass per footprint, approximated as reported flooded km2 per year x 19 years / footprints / area (abs2-summary_auto.csv), pooled per country.
# floods: EM-DAT floods per country from 2000 (emdat_flood_subtypes_17.csv). Technological events: 234 in 2000-2018 over the nine countries, few with a location of their own.
REAL = dict(share=dict(IDN=0.0041, KHM=0.0157, LAO=0.0054, MMR=0.0081, MYS=0.0007, PHL=0.0023, THA=0.0089, TLS=0.003, VNM=0.0107),
            floods=dict(IDN=290, KHM=26, LAO=32, MMR=41, MYS=81, PHL=165, THA=105, TLS=5, VNM=110), tech=300, tech_country_only=0.6)
SIZE_SEED = None  # set by --size-seed: redraw only the event-size field (Thailand test, 16 Dec)
REAL_SETS = {24: dict(sigma=1.8, rho=0.5, ell=0.3), 25: dict(sigma=2.46, rho=0.56, ell=0.17), 28: dict(sigma=2.46, rho=0.56, ell=0.17), 29: dict(sigma=2.46, rho=0.56, ell=0.17), 30: dict(sigma=2.46, rho=0.56, ell=0.17), 31: dict(sigma=2.46, rho=0.56, ell=0.17), 26: dict(sigma=3.0, rho=0.5, ell=0.14), 27: dict(sigma=2.46, rho=0.56, ell=0.17)}
# event sizes of the real-like sets: gamma with variance 5.33, normal scores = sum of smooth fields (share of variance, reach in km) + independent rest; the shares give
# the shared covariances named in the header (solved numerically for this gamma)
EVENT_PARTS = {24: ((0.558, 300.0),), 25: ((0.709, 900.0), (0.204, 25.0)), 28: ((0.709, 900.0), (0.204, 25.0)), 29: ((0.709, 900.0), (0.204, 25.0)), 30: ((0.709, 900.0), (0.204, 25.0)), 31: ((0.709, 900.0), (0.204, 25.0)), 26: ((0.709, 900.0), (0.204, 25.0)), 27: ((0.76, 900.0), (0.19, 25.0))}


def geometry():
    z = dict(np.load(GEO))
    isos, c = np.unique(z["iso"], return_inverse=True)
    lp, ld = np.log(np.maximum(z["pop"], 1)), np.log(z["density"])
    F = np.column_stack([z["feats"], z["river_z"]])
    F = jm.centre((F - F.mean(0)) / F.std(0), c)
    X = np.column_stack([lp, ld, np.log1p(z["city_km"])])
    X = jm.centre((X - X.mean(0)) / X.std(0), c)
    prov, pid = np.unique(z["adm1"], return_inverse=True)
    return dict(z, isos=isos, c=c, C=len(isos), F=F, X=X, pop_rel=np.maximum(z["pop"], 1) / z["pop"].mean(), prov=pid)


def draw_field(g, ell, rng):
    f = np.zeros(len(g["c"]))
    for k in range(g["C"]):
        m = g["c"] == k
        phi, w2 = jm.basis(g["lon"][m], g["lat"][m])
        f[m] = (phi - phi.mean(0)) @ (jm.spectral_weights(ell, w2) * rng.normal(size=len(w2)))
    return f


def draw_field_exact(g, ell, rng):
    """Smooth field with the model's squared-exponential covariance, drawn exactly per country (same scaled coordinates as jm.basis)."""
    f = np.zeros(len(g["c"]))
    for k in range(g["C"]):
        m = np.flatnonzero(g["c"] == k)
        lon, lat = g["lon"][m], g["lat"][m]
        x, y = (lon - (lon.max() + lon.min()) / 2) * np.cos(np.deg2rad((lat.max() + lat.min()) / 2)), lat - (lat.max() + lat.min()) / 2
        h = max(np.abs(x).max(), np.abs(y).max(), 1e-6)
        d2 = ((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2) / h**2
        val, vec = np.linalg.eigh(np.exp(-0.5 * d2 / ell**2))
        f[m] = vec @ (np.sqrt(np.maximum(val, 0)) * rng.normal(size=len(m)))
        f[m] -= f[m].mean()
    return f


BAND_TARGET_SETS = (28, 29, 30, 31)
# real lowest-band ratio per unit (HAND bins 0-1: flooded rate there over the rest), hand_bins.py on the real SEA looks, 16 Dec; logged in cc-status before use
BAND_TARGET = dict(LAO=4.9, KHM=5.7, VNM=5.1, THA=8.5, MMR=6.9, MYS_U0=10.9, MYS_U1=2.3, PHL_U0=12.4, PHL_U1=14.1, IDN_U0=14.5, IDN_U1=4.7, IDN_U2=6.3, IDN_U3=7.2)


def _calibrate_levels(g, ll, level, q, seen, c):
    """As the real-set level calibration in simulate(): country levels such that the look-weighted flooded share per look equals the reported one."""
    w = np.bincount(g["ev_d"], g["ev_n"], len(c))
    r0 = g["views"] / np.maximum(g["views"].sum(1, keepdims=True), 1)
    for k, iso in enumerate(g["isos"]):
        m = np.flatnonzero((c == k) & seen)
        if len(m):
            lo, hi = -15.0, 10.0
            for _ in range(50):
                mid = (lo + hi) / 2
                sh = (r0[m] * (1 - np.exp(-np.exp(ll[m] - level[k] + mid)[:, None] * q[g["unit"][m]]))).sum(1)
                lo, hi = (mid, hi) if (w[m] * sh).sum() / w[m].sum() < REAL["share"][iso] else (lo, mid)
            ll[c == k] += mid - level[k]
            level[k] = mid
    return ll, level


def band_ratio(g, ll, q, seen, u):
    """Expected flooded rate in HAND bins 0-1 over the rest, for unit u (look-weighted views x expected flooded share)."""
    m = np.flatnonzero(seen & (g["unit"] == u))
    w = np.bincount(g["ev_d"], g["ev_n"], len(g["unit"]))[m]
    V = w[:, None] * g["views"][m] / np.maximum(g["views"][m].sum(1, keepdims=True), 1)
    F = V * (1 - np.exp(-np.exp(ll[m])[:, None] * q[u][None, :]))
    return (F[:, :2].sum() / V[:, :2].sum()) / (F[:, 2:].sum() / V[:, 2:].sum())


def match_band(g, s, ll, level, seen, c, rounds=5):
    s, ll, level = s.copy(), ll.copy(), level.copy()
    names = [str(x) for x in g["unit_names"]]
    for _ in range(rounds):
        q = np.exp(-np.stack([g["Lb"][v] @ s[v] for v in range(len(s))]))
        ll, level = _calibrate_levels(g, ll, level, q, seen, c)
        for u, nm in enumerate(names):
            if nm not in BAND_TARGET or not (seen & (g["unit"] == u)).any():
                continue
            lo, hi = np.log(0.01), np.log(60.0)
            for _ in range(40):
                mid = (lo + hi) / 2
                s[u, 0] = np.exp(mid)
                qu = np.exp(-g["Lb"][u] @ s[u])
                lo, hi = (mid, hi) if band_ratio(g, ll, {u: qu}, seen, u) < BAND_TARGET[nm] else (lo, mid)
            s[u, 0] = np.exp((lo + hi) / 2)
    q = np.exp(-np.stack([g["Lb"][v] @ s[v] for v in range(len(s))]))
    ll, level = _calibrate_levels(g, ll, level, q, seen, c)
    return s, q, ll, level


LOGN_SETS = (31,)  # 20 Dec: set 29's normal scores of the event sizes mapped to a log-normal of the same variance (5.33, log SD 1.36) instead of a gamma; rates, EM-DAT stream and recurring pixels as in 29
REC_SETS = (29, 30, 31)  # 30 (17 Dec): set 28 + recurring pixels in EVERY unit at its real shares (results/.../real/recur_all.json, pixel_recur.py 30)
REC_ALL = Path("results/2026-12-13-joint-flood/real/recur_all.json")
REC_DIAG = {}
REC_REMATCH_SLOPE = False  # 17 Dec: rematching the slope as well distorts Viet Nam (recurring share in other bins 0.27 against 0.57); set 29 keeps set 28 slopes
REC_P = 0.35  # chance a recurring pixel is flooded in any one satellite event (middle of the real 25-50% class)
REC_TARGET = dict(THA=(0.53, 0.37), VNM=(0.69, 0.57))  # real share of flooded looks on pixels flooded in 25-50% of their events: (lowest band, other bins); pixel_recur.py, 17 Dec


def rec_targets(g, i):
    """Targets per country: {iso: {unit index: (lowest band, other bins)}}. Set 29: THA and VNM (REC_TARGET); set 30: every unit with a pixel_recur result."""
    names = [str(x) for x in g["unit_names"]]
    if i in (29, 31):
        return {iso: {u: tg for u in np.unique(g["unit"][(g["c"] == list(g["isos"]).index(iso)) & (g["unit"] >= 0)])} for iso, tg in REC_TARGET.items()}
    real = json.loads(REC_ALL.read_text())
    key = "share_flooded_looks_on_pixels_flooded_in_over_25pct_of_their_looks"
    # 17 Dec (stated in cc-status before building): measured where lowest-band pixels have a median of >= 10 looks; with 2-5 looks the 25% class says nothing about
    # recurrence (MYS_U1, IDN_U1-U3), so those take the median over the measured units; units with no flooded looks (TLS) get none
    ok = {k: (v["lowest_band"][key], v["other_bins"][key]) for k, v in real.items() if v["lowest_band"]["median_looks_per_pixel"] >= 10}
    fill = tuple(float(np.median([t[j] for t in ok.values()])) for j in (0, 1))
    out = {}
    for u, nm in enumerate(names):
        r = real.get(nm.lower())
        m = g["unit"] == u
        if r is None or not m.any() or r["lowest_band"]["flooded_looks"] == 0:
            continue
        iso = str(g["isos"][np.bincount(g["c"][m]).argmax()])
        out.setdefault(iso, {})[u] = ok.get(nm.lower(), fill)
    return out


def match_recurring(g, s, ll, level, seen, c, size, rounds=25, targets=None):
    """Recurring share r[d, b] = rho[unit, band] x z_d for THA and VNM districts; rho such that the expected recurring share of flooded looks hits REC_TARGET by band;
    levels such that the TOTAL flooded share per look matches the real one; lowest-segment slope such that the TOTAL lowest-band ratio matches BAND_TARGET."""
    s, ll, level = s.copy(), ll.copy(), level.copy()
    n = len(c)
    zr = np.random.default_rng(29_000)
    z = np.exp(zr.normal(0, 1.0, n) - 0.5)  # district multiplier, mean 1
    w = np.bincount(g["ev_d"], g["ev_n"], n)  # looks per district (recurring looks and views)
    we = np.bincount(g["ev_d"], g["ev_n"] * size, n)  # looks x drawn event size (event-driven flooded looks)
    rel = (g["views"] / np.maximum(g["views"].sum(1, keepdims=True), 1)).astype("f8")
    names = [str(x) for x in g["unit_names"]]
    low = np.arange(g["views"].shape[1]) <= 1
    r = np.zeros_like(rel)
    q = None
    for _ in range(rounds):
        q = np.exp(-np.stack([g["Lb"][v] @ s[v] for v in range(len(s))]))
        for iso, per_unit in targets.items():
            k = list(g["isos"]).index(iso)
            m = np.flatnonzero((c == k) & seen)
            Vb = w[m, None] * rel[m]

            def rec_for(lev):  # recurring share per district and bin such that, at this level, recurring / all flooded looks = target in each band (per unit)
                pbm = 1 - np.exp(-np.exp(ll[m] - level[k] + lev)[:, None] * q[g["unit"][m]])
                E = we[m, None] * rel[m] * pbm
                rr = np.zeros((len(m), rel.shape[1]))
                for u, (tl, to) in per_unit.items():
                    mu = g["unit"][m] == u
                    for band, tgt in ((low, tl), (~low, to)):
                        base = (Vb[mu] * z[m[mu], None] * REC_P)[:, band].sum()
                        rr[np.ix_(mu, band)] = np.minimum(E[np.ix_(mu, band)].sum() * tgt / (1 - tgt) / max(base, 1e-12) * z[m[mu], None], 1.0)
                return rr, E

            lo, hi = -15.0, 10.0  # level jointly with the recurring share: TOTAL flooded share per look = real
            for _ in range(60):
                mid = (lo + hi) / 2
                rr, E = rec_for(mid)
                tot = (E.sum() + (Vb * REC_P * rr).sum()) / w[m].sum()
                lo, hi = (mid, hi) if tot < REAL["share"][iso] else (lo, mid)
            r[m] = rec_for(mid)[0]
            ll[c == k] += mid - level[k]
            level[k] = mid
            if not REC_REMATCH_SLOPE:  # 17 Dec: rematching the slope too diverged for Viet Nam (recurring share collapsed to 0); slopes stay as in set 28
                continue
            u = int(np.bincount(g["unit"][m]).argmax())  # the country's unit (THA, VNM: one each)
            lo2, hi2 = np.log(0.01), np.log(60.0)  # lowest-segment slope: TOTAL lowest-band ratio = real
            for _ in range(40):
                mid2 = (lo2 + hi2) / 2
                s[u, 0] = np.exp(mid2)
                qu = np.exp(-g["Lb"][u] @ s[u])
                F = we[m, None] * rel[m] * (1 - np.exp(-np.exp(ll[m])[:, None] * qu[None, :])) + w[m, None] * rel[m] * REC_P * r[m]
                V = w[m, None] * rel[m]
                rat = (F[:, low].sum() / V[:, low].sum()) / (F[:, ~low].sum() / V[:, ~low].sum())
                lo2, hi2 = (mid2, hi2) if rat < BAND_TARGET[names[u]] else (lo2, mid2)
            s[u, 0] = np.exp((lo2 + hi2) / 2)
    q = np.exp(-np.stack([g["Lb"][v] @ s[v] for v in range(len(s))]))
    return s, q, ll, level, r


def simulate(g, i):
    rng = np.random.default_rng(20261213 + (21 if i in (22, 23) else 25 if i in (27, 28, 29, 30, 31) else i))  # 29: set 28 + recurring pixels (17 Dec)  # 28: set 25 with the real lowest-band ratios (16 Dec)
    c, C, n = g["c"], g["C"], len(g["c"])
    cities, clustered, real = 16 <= i < 20 or i == 26, i >= 20, i in REAL_SETS
    t = dict(set=i, pattern="cities" if cities else "clustered" if clustered else "spread", sigma=float(rng.uniform(0.5, 1.8)), rho=float(rng.beta(2, 2)), ell=float(np.exp(rng.normal(np.log(0.35), 0.3))),
             kappa=float(np.exp(rng.normal(np.log(0.4), 0.4))), alpha_flood=float(np.clip(rng.normal(0.35, 0.35), -0.3, 1.1)), alpha_tech=float(rng.normal(0, 0.1)),
             sigma_rec=0.0 if (cities or i % 2) else float(rng.uniform(0.3, 1.0)), ell_rec=float(np.exp(rng.normal(np.log(0.35), 0.3))), income_slope=float(rng.normal(0.2, 0.2)))
    t["beta"] = rng.normal(0, 0.3, g["F"].shape[1])
    t["gamma_flood"], t["gamma_tech"] = rng.normal(0, 0.3, 3), rng.normal(0, 0.3, 3)
    level = rng.normal(-3.5, 0.7, C)
    if real:
        t |= REAL_SETS[i] | dict(pattern="real-like", kappa=1 / (6.8 if i == 27 else 5.33))
    u = (draw_field_exact if real else draw_field)(g, t["ell"], rng)
    ll = level[c] + g["F"] @ t["beta"] + t["sigma"] * (np.sqrt(t["rho"]) * u + np.sqrt(1 - t["rho"]) * rng.normal(size=n))
    # satellite
    seen = g["n_obs"] >= 1
    s = np.exp(rng.normal(np.log(0.7), 0.6, g["Lb"].shape[2])[None, :] + 0.5 * rng.normal(size=(g["Lb"].shape[0], g["Lb"].shape[2])))
    q = np.exp(-np.stack([g["Lb"][v] @ s[v] for v in range(len(s))]))
    if i in BAND_TARGET_SETS:  # 16 Dec: first-segment slopes set so the expected lowest-band ratio matches the real one per unit; levels recalibrated in turn (match_band)
        s, q, ll, level = match_band(g, s, ll, level, seen, c)
    if real:  # country levels such that the flooded share per look equals the reported one
        w = np.bincount(g["ev_d"], g["ev_n"], n)
        r0 = g["views"] / np.maximum(g["views"].sum(1, keepdims=True), 1)
        for k, iso in enumerate(g["isos"]):
            m = np.flatnonzero((c == k) & seen)
            if len(m):
                lo, hi = -15.0, 10.0
                for _ in range(50):
                    mid = (lo + hi) / 2
                    sh = (r0[m] * (1 - np.exp(-np.exp(ll[m] - level[k] + mid)[:, None] * q[g["unit"][m]]))).sum(1)
                    lo, hi = (mid, hi) if (w[m] * sh).sum() / w[m].sum() < REAL["share"][iso] else (lo, mid)
                ll[c == k] += mid - level[k]
                level[k] = mid
    rec_r = None
    K = np.zeros_like(g["views"], dtype=float)
    si = np.flatnonzero(seen)
    pb = np.zeros_like(K)  # expected flooded share per height bin
    pb[si] = 1 - np.exp(-np.exp(ll[si])[:, None] * q[g["unit"][si]])
    rel = g["views"] / np.maximum(g["views"].sum(1, keepdims=True), 1)
    share = (rel * pb).sum(1)
    e_d = g["ev_d"]
    def draw_size(rng):  # 16 Dec: a function so the event sizes alone can be redrawn (SIZE_SEED); with SIZE_SEED None nothing changes
        size = rng.gamma(t["kappa"], 1 / t["kappa"], len(e_d))
        if clustered:  # same gamma spread per look, but 70% of its (normal-score) variance is a smooth field over the event's districts
            sc = np.zeros(len(e_d))
            for ev in np.unique(g["ev_e"]):
                j = np.flatnonzero(g["ev_e"] == ev)
                if len(j) > 1:
                    phi, w2 = jm.basis(g["lon"][e_d[j]], g["lat"][e_d[j]])
                    sc[j] = phi @ (jm.spectral_weights(0.3, w2) * rng.normal(size=len(w2)))
            size = gamma_dist.ppf(norm.cdf(np.sqrt(0.7) * sc + np.sqrt(0.3) * (eps := rng.normal(size=len(sc)))).clip(1e-9, 1 - 1e-9), t["kappa"], scale=1 / t["kappa"])
            if real:
                x = np.sqrt(1 - sum(a for a, _ in EVENT_PARTS[i])) * rng.normal(size=len(e_d))
                for ev in np.unique(g["ev_e"]):
                    j = np.flatnonzero(g["ev_e"] == ev)
                    lo, la = g["lon"][e_d[j]], g["lat"][e_d[j]]
                    km = 111.2 * np.column_stack([lo * np.cos(np.deg2rad(la.mean())), la])
                    for a, reach in EVENT_PARTS[i]:  # squared-exponential field in km, by random waves
                        W = rng.normal(size=(2, 300)) / reach
                        x[j] += np.sqrt(a * 2 / 300) * np.cos(km @ W + rng.uniform(0, 2 * np.pi, 300)).sum(1)
                size = gamma_dist.ppf(norm.cdf(x).clip(1e-12, 1 - 1e-12), t["kappa"], scale=1 / t["kappa"])
                score["x"] = x
            if i in (22, 23):
                sd = np.sqrt(np.log1p(1 / t["kappa"])) if i == 22 else 1.8
                size = np.exp(sd * (np.sqrt(0.7) * sc + np.sqrt(0.3) * eps) - 0.5 * sd**2)
        return size

    def looks(rng, size):
        K = np.zeros_like(g["views"], dtype=float)
        K_ev = np.minimum(rng.poisson(g["ev_n"] * share[e_d] * size), g["ev_n"].astype(int))
        tot = np.bincount(e_d, weights=K_ev, minlength=n).astype(int)
        for a in si[tot[si] > 0]:
            K[a] = rng.multinomial(tot[a], rel[a] * pb[a] / share[a])
        if rec_r is not None:  # recurring looks: own random stream, so the main stream (and the EM-DAT records) stay as in set 28
            rr = np.random.default_rng(29_001)
            rs = (rel * rec_r).sum(1) * REC_P
            k_rec = np.minimum(rr.binomial(g["ev_n"].astype(int), np.clip(rs[e_d], 0, 1)), g["ev_n"].astype(int) - K_ev)
            K_ev = K_ev + k_rec
            tr_ = np.bincount(e_d, weights=k_rec, minlength=n).astype(int)
            Krec = np.zeros_like(K)
            for a in si[tr_[si] > 0]:
                pv = (rel[a] * rec_r[a]).astype("f8")
                Krec[a] = rr.multinomial(tr_[a], pv / pv.sum())
            K += Krec
            REC_DIAG["K_rec"] = Krec  # diagnostics only
        return K, K_ev

    score = {}
    size = draw_size(rng)
    base = (s, ll, level)
    if i in REC_SETS:  # 17 Dec: recurring pixels (THA, VNM); levels and lowest-segment slopes rematched to the TOTAL flooded share and band ratio, given the drawn event sizes
        s, q, ll, level, rec_r = match_recurring(g, s, ll, level, seen, c, size=size, targets=rec_targets(g, i))
        pb[si] = 1 - np.exp(-np.exp(ll[si])[:, None] * q[g["unit"][si]])
        share = (rel * pb).sum(1)
    K, K_ev = looks(rng, size)
    if i in LOGN_SETS:  # the main stream has been used exactly as in set 29; levels and recurring shares are matched again to the new sizes, and the looks come from their own stream
        sd = np.sqrt(np.log1p(1 / t["kappa"]))
        size = np.exp(sd * score["x"] - 0.5 * sd**2)
        s, q, ll, level, rec_r = match_recurring(g, *base, seen, c, size=size, targets=rec_targets(g, i))
        pb[si] = 1 - np.exp(-np.exp(ll[si])[:, None] * q[g["unit"][si]])
        share = (rel * pb).sum(1)
        K, K_ev = looks(np.random.default_rng(31_000), size)
    if SIZE_SEED is not None:  # same rates, records and everything else (the main random stream is used exactly as without it); only the looks are new
        r2 = np.random.default_rng(SIZE_SEED)
        size = draw_size(r2)
        K, K_ev = looks(r2, size)
    # recording
    rec = t["sigma_rec"] * draw_field(g, t["ell_rec"], rng)
    if cities:
        for k in range(C):
            m = np.flatnonzero(c == k)
            for h in m[np.argsort(-g["density"][m] * (g["pop"][m] >= np.median(g["pop"][m])))[:1]]:
                km = 111.2 * np.hypot((g["lon"][m] - g["lon"][h]) * np.cos(np.deg2rad(g["lat"][h])), g["lat"][m] - g["lat"][h])
                rec[m] += 2.0 * np.exp(-((km / 80.0) ** 2))
    rec = jm.centre(rec, c)
    llc = jm.centre(ll, c)
    acf = t["alpha_flood"] + 0.1 * rng.normal(size=C)
    dev = {}
    d = dict(K=K, K_ev=K_ev)
    per_year = {"flood": np.exp(rng.normal(0.6, 0.6, C)), "tech": np.exp(rng.normal(0.2, 0.6, C))}
    Y = 24
    if real:
        r = np.array([REAL["floods"][iso] for iso in g["isos"]], float)
        per_year = {"flood": r / Y, "tech": REAL["tech"] * r / r.sum() / Y}
    g_inc = rng.normal(0, 0.15, (C, 1)) + np.linspace(-1, 1, Y)[None, :] * rng.uniform(0.2, 0.8, (C, 1))
    g_inc -= g_inc.mean(1, keepdims=True)
    walk = np.cumsum(rng.normal(0, 0.1, Y))
    for name, al in (("flood", acf), ("tech", np.full(C, t["alpha_tech"]))):
        lw = np.log(g["pop_rel"]) + g["X"] @ t[f"gamma_{name}"] + rec + al[c] * llc
        dev[name] = lw
        rate = per_year[name][:, None] * np.exp((walk - walk.mean())[None, :] + (t["income_slope"] * g_inc if name == "flood" else 0))
        counts = rng.poisson(rate)
        if name == "flood":
            d["counts"], d["income"] = counts, g_inc
        recs, rc = [], []
        for k in range(C):
            m = np.flatnonzero(c == k)
            w = np.exp(lw[m] - lw[m].max())
            for centre in rng.choice(m, size=counts[k].sum(), p=w / w.sum()):
                kind = rng.choice(3, p=[0.14, 0.26, REAL["tech_country_only"]] if real and name == "tech" else [0.35, 0.5, 0.15])
                if kind == 2:
                    continue  # names only the country: no information on where
                extra = min(rng.geometric(0.4) - 1, 12)
                near = m[np.argsort((g["lon"][m] - g["lon"][centre]) ** 2 + (g["lat"][m] - g["lat"][centre]) ** 2)]
                pool = near[:1 + 3 * extra]  # named units: the centre's and a random pick of nearby ones
                pick = np.concatenate([[centre], rng.choice(pool[1:], size=extra, replace=False)]) if extra else np.array([centre])
                unit = pick if kind == 0 else m[np.isin(g["prov"][m], np.unique(g["prov"][pick]))]
                if len(unit) < len(m):
                    recs.append(np.unique(unit).astype(int))
                    rc.append(k)
        d[name] = (recs, np.array(rc))
    # DesInventar for Viet Nam: records per province
    v = np.flatnonzero(g["isos"] == "VNM")[0]
    m = c == v
    ids = np.unique(g["prov"][m])
    prov = np.where(m, np.searchsorted(ids, g["prov"]), -1)
    pp = np.bincount(prov[m], weights=g["pop"][m])
    lz = np.log(pp)
    lz = (lz - lz.mean()) / lz.std()
    t["di_alpha"], t["di_pop"] = float(rng.normal(0.4, 0.3)), float(rng.normal(0.2, 0.2))
    lbar = np.bincount(prov[m], weights=g["pop"][m] * llc[m]) / pp
    d["di"] = dict(prov=prov, logpop_z=lz, counts=rng.poisson(np.exp(1.9 + t["di_pop"] * lz + t["di_alpha"] * lbar) * rng.gamma(3.0, 1 / 3.0, len(pp))))
    if rec_r is not None:
        t["rec_r_mean"] = {str(iso): float(rec_r[c == k].mean()) for k, iso in enumerate(g["isos"]) if rec_r[c == k].any()}
    return t, d, dict(share=share, ll=ll, llc=llc, rec=rec, recgeo={k: dev[k] - np.log(g["pop_rel"]) for k in dev}, level=level, alpha_c=acf, s_true=s, size_look=size, rec_true=np.zeros(len(c)) if rec_r is None else (rel * rec_r).sum(1) * REC_P)  # s_true, size_look: diagnostics only (15 Dec), not used in fitting


def release_memory(every=60, log_every=10):
    """19 Dec: hand freed memory back to the system, once now and then every `every` seconds in a background thread, and print the memory in use.
    Compiling leaves about 0.4 GB freed but not returned. Storage only: no effect on the model, the seed or the draws. Returns the event that stops the thread."""
    import ctypes
    import gc
    import threading

    libc, stop, t0 = ctypes.CDLL("libc.so.6"), threading.Event(), time.time()

    def used():
        with open("/proc/self/status") as f:
            return next(int(x.split()[1]) // 1024 for x in f if x.startswith("RssAnon"))

    def loop():
        i = 0
        while not stop.wait(every):
            before = used()
            libc.malloc_trim(0)
            if i % log_every == 0:
                print(f"memory {time.time() - t0:.0f} s into sampling: {before} MB, {used()} MB after release", flush=True)
            i += 1

    before = used()
    gc.collect()
    libc.malloc_trim(0)
    print(f"memory after compiling: {before} MB, {used()} MB after release", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    return stop


def fit(m, draws, seed=1, cores=4, tune=None, sampler=None, disk=None, starts=None):
    if disk is not None:  # 17 Dec (--disk): draws on disk, nutpie called directly as in fit_real.py (storage only: same model, seed, 4 chains, target_accept 0.9; warm-up not kept)
        import shutil

        import nutpie

        shutil.rmtree(disk, ignore_errors=True)
        disk.mkdir(parents=True)
        names = [v.name for v in m.free_RVs + m.deterministics]
        compiled = nutpie.compile_pymc_model(m, backend="numba", var_names=names)
        if starts is not None:  # 19 Dec (--rec-start): starting values of the recurring terms from the looks (rec_start.py); same model
            import model_final as mfin
            import rec_start

            g, d = starts
            seen = np.flatnonzero(g["n_obs"] >= 1)
            compiled = rec_start.with_starts(compiled, m, g, d, mfin.mixed_centred(g, d, seen), seen, seed=seed)[0]
        stop = release_memory()
        try:
            return nutpie.sample(compiled, chains=4, cores=cores, tune=tune or draws, draws=draws, seed=seed, target_accept=0.9, save_warmup=False, progress_bar=False,
                                 zarr_store=nutpie.zarr_store.LocalStore(str(disk)), **(sampler or {}))
        finally:
            stop.set()
    with m:
        return pm.sample(nuts_sampler="nutpie", chains=4, cores=cores, tune=tune or draws, draws=draws, target_accept=0.9, random_seed=seed, progressbar=False, nuts_sampler_kwargs=sampler or {})


def dataset(f):
    return f.posterior.to_dataset() if hasattr(f.posterior, "to_dataset") else f.posterior


def recovery(g, t, d, tr, f, structure):
    import arviz as az

    p = dataset(f)
    g_ = lambda k: p[k].stack(s=("chain", "draw")).transpose(..., "s").values  # noqa: E731
    keep = [k for k in p.data_vars if k not in ("log_lam", "log_lam_seen", "z", "z_rec", "log_s", "err_seen", "pred_all") and not k.startswith("e_")]  # e_*: standard normals the rates are built from
    dg = az.summary(p, var_names=keep, kind="diagnostics")
    dl = az.summary(p, var_names=["log_lam"], kind="diagnostics")
    out = dict(set=t["set"], pattern=t["pattern"], structure=structure, floods=len(d["flood"][0]), tech=len(d["tech"][0]), max_rhat=float(dg["r_hat"].max()), worst=str(dg["r_hat"].idxmax()), min_ess=float(dg["ess_bulk"].min()),
               rhat_lam=float(dl["r_hat"].max()), rhat_lam_99=float(dl["r_hat"].quantile(0.99)), share_lam_above_101=float((dl["r_hat"] > 1.01).mean()), min_ess_lam=float(dl["ess_bulk"].min()), divergences=int(f.sample_stats["diverging"].sum()))
    key = [k for k in dg.index if k.split("[")[0] in ("sigma", "rho", "ell", "noise", "kappa", "alpha_flood", "alpha_tech", "alpha_c_flood", "sigma_rec", "ell_rec", "gamma_flood", "gamma_tech", "beta", "di_alpha", "event_size", "event_ell")]
    out["max_rhat_key"], out["worst_key"], out["min_ess_key"] = float(dg.loc[key, "r_hat"].max()), str(dg.loc[key, "r_hat"].idxmax()), float(dg.loc[key, "ess_bulk"].min())
    out["terms_above_101"] = {k: round(float(v), 3) for k, v in dg["r_hat"].sort_values(ascending=False).items() if v > 1.01}
    out["event"] = {k: [round(float(v), 3) for v in np.quantile(g_(k), [0.055, 0.5, 0.945])] for k in ("event_size", "event_ell") if k in p}
    out["worst5"] = {k: round(float(v), 3) for k, v in dg["r_hat"].sort_values(ascending=False).head(5).items()}
    rows = []
    for k in ("sigma", "rho", "ell", "kappa", "alpha_flood", "alpha_tech", "sigma_rec", "ell_rec", "income_slope", "di_alpha", "di_pop", "beta", "gamma_flood", "gamma_tech"):
        if k not in p or (k == "ell_rec" and t["sigma_rec"] == 0):
            continue
        x = np.atleast_2d(g_(k))
        for j, true in enumerate(np.atleast_1d(t[k])):
            lo, md, hi = np.quantile(x[j], [0.055, 0.5, 0.945])
            rows.append(dict(set=t["set"], pattern=t["pattern"], structure=structure, parameter=k, index=j, true=float(true), median=md, lo89=lo, hi89=hi, inside=bool(lo <= true <= hi)))
    L = g_("log_lam")
    lo, md, hi = np.quantile(L, [0.055, 0.5, 0.945], axis=1)
    tr["rate_q"] = np.stack([lo, md, hi])
    inside = (lo <= tr["ll"]) & (tr["ll"] <= hi)
    seen = g["n_obs"] >= 1
    mc, c = jm.centre(md, g["c"]), g["c"]
    cor = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
    noexp = jm.centre(g["F"] @ g_("beta").mean(1), c)
    out |= dict(cover_seen=float(inside[seen].mean()), cover_gap=float(inside[~seen].mean()), cor_seen=cor(mc[seen], tr["llc"][seen]), cor_gap=cor(mc[~seen], tr["llc"][~seen]), cor_gap_features_only=cor(noexp[~seen], tr["llc"][~seen]),
                width_seen=float(np.median((hi - lo)[seen])), width_gap=float(np.median((hi - lo)[~seen])))
    # recording geography of floods: covariates + field, without the flood-rate part
    idx = np.linspace(0, L.shape[1] - 1, 400).astype(int)
    R = g["X"] @ g_("gamma_flood")[:, idx]
    if structure == "field":
        zr, sr, lr = g_("z_rec")[..., idx], g_("sigma_rec")[idx], g_("ell_rec")[idx]
        for k in range(g["C"]):
            m = c == k
            phi, w2 = jm.basis(g["lon"][m], g["lat"][m])
            R[m] += sr * ((phi - phi.mean(0)) @ (jm.spectral_weights(lr[None, :], w2[:, None]) * zr[k]))
    true_r = jm.centre(g["X"] @ t["gamma_flood"] + tr["rec"], c)
    lo, md, hi = np.quantile(R, [0.055, 0.5, 0.945], axis=1)
    out |= dict(rec_cover=float(((lo <= true_r) & (true_r <= hi)).mean()), rec_cor=cor(md, true_r), rec_true_sd=float(true_r.std()))
    e = lambda a: a - a.mean()  # noqa: E731
    # does recording leak into the flood field? error of the flood field against the true recording geography
    out["leak"] = cor(e(mc - tr["llc"]), true_r)
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", type=int)
    ap.add_argument("structure", choices=["field", "covs"])
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=0, help="warm-up steps; default: same as --draws")
    ap.add_argument("--adapt", default="diag", choices=["diag", "low_rank"], help="how the sampler learns which parameters move together")
    ap.add_argument("--cutoff", type=float, default=100.0, help="low_rank only: directions with eigenvalues between 1/cutoff and cutoff are ignored")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rec-start", action="store_true", help="with --disk and model_recurmf: starting values of the recurring terms from the looks (rec_start.py)")
    ap.add_argument("--disk", action="store_true", help="draws on disk (nutpie zarr store, sim/trace_<name>.zarr), nutpie called directly")
    ap.add_argument("--model", default="model", help="module holding build(), for comparing versions")
    ap.add_argument("--size-seed", type=int, default=None, help="redraw only the event-size field with this seed")
    ap.add_argument("--shared-end", default=None, choices=["low", "high"], help="model_shared only: use the low or high end of the measured shared error")
    a = ap.parse_args()
    globals()["SIZE_SEED"] = a.size_seed
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a.structure}_{a.set:02d}{a.tag}"
    g = geometry()
    t, d, tr = simulate(g, a.set)
    d["shared_end"] = a.shared_end
    m = importlib.import_module(a.model).build(g, d, recording_field=a.structure == "field")
    if getattr(importlib.import_module(a.model), "LOW_BAND", False):  # 16 Dec, model_lowband.py: truth on the model's scale (log rate at the lowest occupied HAND bin)
        import model_final as mfin

        tr["ll"] = tr["ll"] - mfin.low_band_shift(g, tr["s_true"])
        tr["llc"] = jm.centre(tr["ll"], g["c"])
    t0 = time.time()
    smp = dict(adaptation=a.adapt) | (dict(mass_matrix_eigval_cutoff=a.cutoff) if a.adapt == "low_rank" else {})
    f = fit(m, a.draws, tune=a.tune, sampler=None if a.disk else smp, disk=(OUT / f"trace_{name}.zarr").resolve() if a.disk else None, starts=(g, d) if a.rec_start else None)
    sec = round(time.time() - t0)
    out, rows = recovery(g, t, d, tr, f, a.structure)
    st = f.sample_stats
    out["shared_error"] = getattr(m, "shared", None)
    out |= dict(seconds=sec, draws=a.draws, tune=a.tune or a.draws, adapt=a.adapt, cutoff=a.cutoff, steps_per_draw=float(st["n_steps"].mean()) if "n_steps" in st else None,
               steps_max=float(st["n_steps"].max()) if "n_steps" in st else None, depth_mean=float(st["depth"].mean()) if "depth" in st else None, depth_max=int(st["depth"].max()) if "depth" in st else None)
    ps = dataset(f)  # draws of all single-number parameters (chain x draw) and of the recording field's weights, to study poor mixing
    np.savez_compressed(OUT / f"draws_{name}.npz", **{k: ps[k].values for k in ps.data_vars if ps[k].ndim == 2}, **({"z_rec": ps["z_rec"].values.astype("f4")} if "z_rec" in ps else {}))
    sn = g["n_obs"] >= 1  # 15 Dec: draws of each country's mean log rate over seen districts, to test country-level coverage (Thailand diagnosis)
    lld = ps["log_lam"].values.reshape(-1, len(sn)) if "log_lam" in ps else None
    cm = None if lld is None else np.stack([lld[:, sn & (g["c"] == k)].mean(1) if (sn & (g["c"] == k)).any() else np.full(len(lld), np.nan) for k in range(g["C"])]).astype("f4")
    ctrue = np.array([tr["ll"][sn & (g["c"] == k)].mean() if (sn & (g["c"] == k)).any() else np.nan for k in range(g["C"])])
    np.savez_compressed(OUT / f"rate_{name}.npz", q=tr["rate_q"], true=tr["ll"], **({} if cm is None else dict(cmean=cm, ctrue=ctrue)))
    if getattr(importlib.import_module(a.model), "SAVE_POST", False):  # 16 Dec (model_curve1save.py): 100 draws of every free parameter, from the trace already held;
        # the error field and the rate prediction are rebuilt from them afterwards (rebuild_parts.py), so the fit stores nothing extra while sampling
        pick = lambda k: ps[k].values.reshape(-1, *ps[k].shape[2:])[:: max(1, ps[k].shape[0] * ps[k].shape[1] // 100)][:100]  # noqa: E731
        try:
            keys = [v.name for v in m.free_RVs] + ["log_lam", "s", "kappa", "level"]  # level added 16 Dec (level-against-slope check)
            np.savez_compressed(OUT / f"post_{name}.npz", **{k: pick(k) for k in dict.fromkeys(keys) if k in ps})
        except Exception as exc:  # never lose the fit's own outputs over this extra file
            print("post draws not saved:", repr(exc), flush=True)
    if "rec_share" in ps:  # 17 Dec, model_recur.py: recurring wet share per look of seen districts, quantiles against the truth (0 where the set has none)
        rq = np.quantile(ps["rec_share"].values.reshape(-1, int(sn.sum())), [0.055, 0.5, 0.945], axis=0)
        rt = tr["rec_true"][sn]
        out["rec_share"] = dict(cover=float(((rq[0] <= rt) & (rt <= rq[2])).mean()), true_mean=float(rt.mean()), median_mean=float(rq[1].mean()),
                                by_country={str(iso): [round(float(rt[g["c"][sn] == k].mean()), 5), round(float(rq[1][g["c"][sn] == k].mean()), 5)] for k, iso in enumerate(g["isos"]) if (g["c"][sn] == k).any()})
        np.savez_compressed(OUT / f"recshare_{name}.npz", q=rq, true=rt)
    pd.DataFrame(rows).to_csv(OUT / f"par_{name}.csv", index=False)
    (OUT / f"fit_{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
