"""FINAL CANDIDATE, 14 Dec 2026: model_rec.py with a calibrated shared satellite error (shared_calib.py) whose size is a parameter: err_size, log-normal around 1 with the
scatter found by redrawing events. Reason: in the real-like sets the plain measurement read 10-25% low and set 26 covered 0.85 instead of 0.89.

From model_rec.py: model_wide.py with guided sampling of the recording field's weights (rec_field.py): same model and priors, another path for the sampler.

From model_wide.py: WIDE VERSION, 14 Dec 2026: model_shared.py with the same structure, but priors and field resolution that reach values reported for real data:
country level N(-6, 3) instead of N(-3, 1.5): flooded shares per footprint of a typical district from about 0.00002 to 0.3 (89% range);
spread sigma HalfNormal(2.5) instead of 1.5; reach LogNormal(log 0.3, 0.6) instead of (log 0.35, 0.4), 89% range 0.11 to 0.78 of a country's half-width;
flood field from 199 sine functions (16 per axis, lowest frequencies) instead of 100: keeps 99% of the variance at reach 0.17 and 95% at 0.14 (before 88% and 77%);
cap on the shared part of the event error 95% of the single-look spread instead of 80% (it only guards against dividing by zero). The recording field is unchanged.
SHARED-ERROR VERSION (model_guided.py + one satellite error field per landmass, so that one flood may hit neighbouring districts together; see shared_error()).
The joint flood model (task 13 Dec): one hidden flood rate per district, seen through several records. Used unchanged for simulated and real data.

Hidden rate, district d in country c (lam_d = floods per year reaching the lowest ground, relative to the satellite record):
    log lam_d = level_c + F_d beta + sigma * ( sqrt(rho) * u_d + sqrt(1 - rho) * v_d )
    u_d = smooth Gaussian-process field per country (Hilbert-space form, scaled to unit variance, sums to zero), v_d = independent noise.
    One total size (sigma) and one mixing weight (rho), so field and noise no longer compete for size (the BYM2 idea, Besag-York-Mollie).
Satellite: for each event e that saw district d, flooded pixel-views K_de ~ NegativeBinomial( mean = N_de * share_d, shape = kappa ),
    share_d = average over the district's height bins of 1 - exp(-lam_d q_b), q_b = exp(-terrain curve), never rising with height.
    Events are the repeated looks: their spread within a district gives kappa, so event noise is not confused with district differences
    (the first version used one total per district; kappa then did not converge on simulated data).
    The split of K_d over height bins informs the curve, with each district-event counted as ``BIN_WEIGHT`` independent looks.
Named floods (EM-DAT): one event = one term: P(event's centre lies in the named units) = sum over named d of w_d / sum over country of w_d,
    log w_d = log population + X_d gamma + recfield_d + alpha_c * (log lam_d, centred within the country).
    alpha = 0: naming follows people and recording only; alpha = 1: it follows the satellite-anchored flood rate in full. alpha is shrunk to 0.
Technological events (placebo): the same form, with its own gamma and its own loading alpha_tech, and the same recording field.
Yearly flood counts per country: Poisson(exp(total_c + year walk_y + income slope * income_cy)). These carry no information on where floods are.
DesInventar (where present): records per province ~ NegativeBinomial with its own population slope and loading on the rate.
"""

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from rec_field import recording
from shared_calib import calibrate, trim
from scipy.optimize import nnls

BIN_WEIGHT: float | None = 20.0  # chosen on 13 Dec (model.py), not derived; None = weight 1 per flooded pixel (model_curve1.py)
M, CBOX = 10, 1.5  # recording field
IDIO = False  # model_idio.py: the part of the single-look spread NOT shared is a parameter; weights and kappa follow from it
LAST_M1 = None
LOOK_WT: bool | str = True  # weight per look (see shared_error): True fixed (model_final), False none (model_noweight), "avg" (model_avgweight)
WT_CAP: float | None = None  # model_cap*.py: shared part inside the look weight at most WT_CAP x single (None: no cap; the error field itself is unchanged)
SAVE_PARTS = False  # 16 Dec: also store the error field (err_seen) and the rate prediction before district noise (pred_all) as Deterministics; no change to the density (model_curve1save.py, guide_check.py)
LOW_BAND = False  # model_lowband.py (16 Dec, Jan approved fix (c)): the log rate is measured at each unit's lowest occupied HAND bin, not at HAND = 0 (q relative to that bin)
RECUR = False  # model_recur.py (17 Dec, Jan approved option B): recurring wet share per district, separate from event floods, not scaled by event size (see negbin_rec_sum)
REC_FAST = False  # 17 Dec: negbin_rec_sum_fast (same density, gamma functions only where K > 0); switched on only after the identity check
REC_EXACT: bool | str = False  # "op": the same law through conv_op.py (look by look, little memory). 17 Dec variant 2: exact sum of the event part (negative binomial) and the recurring part (Poisson) instead of the moment match (negbin_rec_exact)
REC_CENTRED = False  # 17 Dec variant 1: district log recurring shares sampled directly (centred) instead of as standard normals (same model)
REC_SPREAD: str | bool = False  # 19 Dec (Jan: "Yes, per country"), model_recurpc.py: "country": one district spread per country, tied by a common distribution, and the MEDIAN level sampled; needs REC_CENTRED "mixedfull"
REC_SPREAD_PRIOR = (np.log(0.4), 0.7, 0.5)  # log of the typical country's spread ~ Normal(first, second); SD of countries around it (log scale) ~ HalfNormal(third)
REC_SD = 0.01  # prior scale of the recurring share per look (half-normal, mode 0: the term is shrunk towards zero); real total flooded share per look is about 0.009
MIX = False  # model_mix.py: event size per look is a two-part gamma mixture with mean 1 (main shape kappa, heavier part kappa x h with weight omega); omega -> 0 is plain gamma
SIZE_MU = 0.0  # prior log median of err_size; only the diagnostic model_finaltrue.py changes it
SIZE_SD = None  # prior log SD of err_size; None: from the calibration (model_finalsize.py sets 0.5)
MX = 16  # flood field: sine functions per axis, then only those up to the highest single-axis frequency
L0, LSD = -6.0, 3.0  # country level of the log rate


def basis(lon, lat, m=M, cbox=CBOX):
    """Sine basis on one country's centroids scaled to [-1, 1] by the longer half-side; returns (Phi, summed squared frequencies)."""
    cx, cy = (lon.max() + lon.min()) / 2, (lat.max() + lat.min()) / 2
    x, y = (lon - cx) * np.cos(np.deg2rad(cy)), lat - cy
    h = max(np.abs(x).max(), np.abs(y).max(), 1e-6)
    om = np.pi * np.arange(1, m + 1) / (2 * cbox)
    px = np.sin(om * (x[:, None] / h + cbox)) / np.sqrt(cbox)
    py = np.sin(om * (y[:, None] / h + cbox)) / np.sqrt(cbox)
    return (px[:, :, None] * py[:, None, :]).reshape(len(x), -1), (om[:, None] ** 2 + om[None, :] ** 2).ravel()


def fine_basis(lon, lat):
    phi, w2 = basis(lon, lat, m=MX)
    keep = w2 <= (np.pi * (MX + 0.5) / (2 * CBOX)) ** 2
    return phi[:, keep], w2[keep]


def low_bins(g):
    """Lowest HAND bin with any pixel-views, per unit (bin 1 where the lower bin edges tie at HAND = 0)."""
    out = np.zeros(g["Lb"].shape[0], int)
    for u in range(len(out)):
        v = g["views"][g["unit"] == u].sum(0)
        out[u] = int(np.flatnonzero(v > 0)[0]) if (v > 0).any() else 0
    return out


def low_band_shift(g, s):
    """Per district: how much lower the log rate at its unit's lowest occupied bin is than at HAND = 0, for terrain slopes s (units x segments)."""
    lb0 = low_bins(g)
    sh = np.array([g["Lb"][u][lb0[u]] @ s[u] for u in range(len(lb0))])
    out = np.where(g["unit"] >= 0, sh[np.maximum(g["unit"], 0)], np.nan)
    for k in np.unique(g["c"]):  # districts without a unit (no satellite table): their country's mean over districts with one
        m = g["c"] == k
        out[m & np.isnan(out)] = np.nanmean(out[m]) if np.isfinite(out[m]).any() else 0.0
    return out


def centre(v, c):
    """Subtract the country mean (numpy, columns allowed)."""
    v = np.array(v, float)
    for k in np.unique(c):
        v[c == k] -= v[c == k].mean(0)
    return v


def spectral_weights(ell, w2, lib=np):
    """Square-root spectral weights of a squared-exponential field with variance 1."""
    return lib.sqrt(2 * np.pi * ell**2 * lib.exp(-0.5 * ell**2 * w2))


def negbin_sum(K, logn, log_share, ev, kappa, cut=100, wt=None):
    """Summed negative-binomial log-likelihood over all looks (constants in K dropped), written so the costly gamma functions are needed only for small counts.

    For K > cut: log Gamma(K + kappa) = log Gamma(K) + kappa log K + kappa (kappa - 1) / (2K) + terms below 1e-4 per look, so their sum needs two stored numbers.
    ``wt``: weight per look (see shared_error); 1 = the ordinary likelihood.
    """
    K = np.asarray(K, float)
    wt = np.ones(len(K)) if wt is None else wt
    lo = K <= cut
    small, inv = np.unique(K[lo], return_inverse=True)
    big, wb = K[~lo], wt[~lo]
    if isinstance(wt, np.ndarray):
        gam = (np.bincount(inv, wt[lo]) * pt.gammaln(small + kappa)).sum() - wt.sum() * pt.gammaln(kappa) + kappa * (wb * np.log(big)).sum() + 0.5 * kappa * (kappa - 1) * (wb / big).sum()
    else:  # weights in the graph (model_idio.py): the same terms, summed look by look
        gam = (wt[lo] * pt.gammaln(small + kappa)[inv]).sum() - wt.sum() * pt.gammaln(kappa) + kappa * (wb * np.log(big)).sum() + 0.5 * kappa * (kappa - 1) * (wb / big).sum()
    logmu = logn + log_share[ev]
    return gam + wt.sum() * kappa * pt.log(kappa) + (wt * K * logmu).sum() - (wt * (K + kappa) * pt.log(kappa + pt.exp(logmu))).sum()


def negbin_mix_sum(K, logn, log_share, ev, kappa, omega, h, cut=100, wt=None):
    """Like negbin_sum, but each look's event size is a mix of two mean-1 gammas: shape kappa with weight 1 - omega, shape kappa x h (heavier) with weight omega.

    Per look: log[(1 - omega) NB(K | mu, kappa) + omega NB(K | mu, kappa h)], constants in K dropped (the same in both parts). Same large-count expansion as negbin_sum.
    """
    K = np.asarray(K, float)
    wt = np.ones(len(K)) if wt is None else wt
    lo = K <= cut
    small, inv = np.unique(K[lo], return_inverse=True)
    Kb = np.maximum(K, 1.0)
    logmu = logn + log_share[ev]
    mu = pt.exp(logmu)

    def part(k):
        lg_small = pt.gammaln(small + k)[inv]
        lg = pt.zeros(len(K))
        lg = pt.set_subtensor(lg[np.flatnonzero(lo)], lg_small)
        lg = pt.set_subtensor(lg[np.flatnonzero(~lo)], k * np.log(Kb[~lo]) + 0.5 * k * (k - 1) / Kb[~lo])  # log Gamma(K) dropped: same in both parts
        return lg - pt.gammaln(k) + k * pt.log(k) + K * logmu - (K + k) * pt.log(k + mu)

    per = pt.logaddexp(pt.log1p(-omega) + part(kappa), pt.log(omega) + part(kappa * h))
    return (wt * per).sum()


KM_EDGES = np.array([0, 25, 50, 100, 200, 300, 500, 800, 1500.0])
KM_REACH = np.array([25, 50, 100, 200, 400, 800.0])


def km_apart(lon, lat, a, b):
    return 111.2 * np.hypot((lon[a] - lon[b]) * np.cos(np.deg2rad((lat[a] + lat[b]) / 2)), lat[a] - lat[b])


def shared_error(g, K_ev, keep=0.99, end=None, boot=200):
    """What the districts of one satellite event share, measured from the repeated looks alone (no flood rate, covariate or true value used).

    z of a look: flooded pixels relative to the district's own average over events. 1 + shared part = average z z' of two districts in the SAME event, divided by the
    average z z' across DIFFERENT events, by distance (0 shared when event sizes are independent between districts). Dividing by the different-event average matters:
    the district's average is itself an estimate, and without it the shared part read 5-7% and the spread of single looks 10% too low (check_shared_size.py).
    A sum of bell curves with weights >= 0 is fitted to the shared part. The error of two districts' averages then has covariance sum over common events of (look weight x look weight x shared part).
    ``end``: "low" / "high" = size AND reach both at their own 5.5% / 94.5% point when events are redrawn at random (a wide test: both extremes at once).
    Returns: A (seen districts x columns; error of the log average = A @ standard normals), its variance per district, weight per look, and a summary.
    The weight per look undoes double counting: the spread 1/kappa of single looks already contains the shared part, which the error field now carries.
    """
    n, e_d, K, N, E = len(g["c"]), g["ev_d"], np.asarray(K_ev, float), g["ev_n"].astype(float), g["ev_e"]
    Kt, Nt, nl = np.bincount(e_d, K, n), np.bincount(e_d, N, n), np.bincount(e_d, minlength=n)
    ok = (Kt[e_d] >= 20) & (nl[e_d] >= 3)
    mu = N * (Kt / np.maximum(Nt, 1))[e_d]
    z = np.where(ok, K / np.maximum(mu, 1e-12), 0.0)
    groups = [np.flatnonzero(E == e) for e in np.unique(E)]
    num, den = np.zeros((len(groups), len(KM_EDGES) - 1)), np.zeros((len(groups), len(KM_EDGES) - 1))
    for q, j in enumerate(groups):
        j = j[ok[j]]
        a, b = np.triu_indices(len(j), 1)
        h = np.digitize(km_apart(g["lon"][e_d[j]], g["lat"][e_d[j]], a, b), KM_EDGES) - 1
        u = h < num.shape[1]
        zz, looks = z[j][a] * z[j][b], np.sqrt(nl[e_d[j]][a] * nl[e_d[j]][b])
        num[q] = np.bincount(h[u], zz[u], num.shape[1])
        den[q] = np.bincount(h[u], ((looks - zz) / (looks - 1))[u], num.shape[1])  # the same product across different events
    ratio = lambda a, b: a.sum(0) / np.maximum(b.sum(0), 1) - 1  # noqa: E731
    by_km = ratio(num, den)
    mid = (KM_EDGES[1:] + KM_EDGES[:-1]) / 2
    curve = lambda v: nnls(np.exp(-0.5 * (mid[:, None] / KM_REACH) ** 2), v)[0]  # noqa: E731
    size_reach = lambda v: (v.sum(), np.sqrt((v * KM_REACH**2).sum() / max(v.sum(), 1e-12)))  # noqa: E731
    amp, single, log_sd, calib = calibrate(g, K)
    stretch = 1.0
    if end is not None:
        raise ValueError("the size is a parameter here; fixed low/high ends belong to model_wide.py")
    amp = trim(amp, 0.95 * single)  # takes from the shortest reach only
    at0 = amp.sum()
    m1 = np.maximum(mu, 1e-3)
    global LAST_M1
    LAST_M1 = m1
    wt = (1 / m1 + single) / (1 / m1 + single - (at0 if WT_CAP is None else min(at0, WT_CAP * single)))
    lw = m1 / (1 + m1 * single)  # information of a look about the district's average
    lw = lw / np.bincount(e_d, lw, n)[e_d]
    seen = np.flatnonzero(g["n_obs"] >= 1)
    land, A, var = g["unit"][seen], [], np.zeros(len(seen))
    for u in np.unique(land):
        i = np.flatnonzero(land == u)
        pos = np.full(n, -1)
        pos[seen[i]] = np.arange(len(i))
        evs = np.unique(E[pos[e_d] >= 0])
        B = np.zeros((len(i), len(evs)))
        at = np.flatnonzero(pos[e_d] >= 0)
        B[pos[e_d[at]], np.searchsorted(evs, E[at])] = lw[at]
        a, b = np.meshgrid(seen[i], seen[i], indexing="ij")
        S = (B @ B.T) * (np.exp(-0.5 * (km_apart(g["lon"], g["lat"], a, b)[:, :, None] / (stretch * KM_REACH)) ** 2) @ amp)
        val, vec = np.linalg.eigh(S)
        val, vec = np.maximum(val[::-1], 0), vec[:, ::-1]
        # drop the smallest directions: together at most 1% of the variance, or an error of 0.022 on the log rate (a satellite average is uncertain by 0.2 or more)
        left = val.sum() - np.concatenate([[0.0], np.cumsum(val)])
        k = int(np.argmax(left <= max((1 - keep) * val.sum(), 5e-4 * len(i))))
        A.append((i, vec[:, :k] * np.sqrt(val[:k])))
        var[i] = (A[-1][1] ** 2).sum(1)
    if LOOK_WT == "avg":  # the field carries the district's weighted AVERAGE of its looks' shared parts: given it, a look keeps shared x (1 - 2 lw + sum lw^2)
        s2 = np.bincount(e_d, lw**2, n)[e_d]
        wt = (1 / m1 + single) / (1 / m1 + single - at0 * np.clip(2 * lw - s2, 0.0, 1.0))
    elif not LOOK_WT:
        wt = np.ones_like(wt)
    return A, var, wt, dict(look_wt=LOOK_WT, wt_cap=WT_CAP, calib=calib, log_sd=round(log_sd, 3), end=end, reach_km=round(float(stretch * size_reach(amp)[1])), by_km=by_km.round(3).tolist(), shared=round(float(at0), 3), single=round(single, 3), error_sd=np.sqrt(np.quantile(var, [0.1, 0.5, 0.9])).round(3).tolist(), columns=int(sum(a.shape[1] for _, a in A)))


def negbin_rec_sum(K, logn, log_ev, rec, ev, kappa, wt, kmax=1e6):
    """Looks with two parts (model_recur.py): event floods, mean n x share x exp(err), scaled by the look's gamma event size (shape kappa), plus recurring water,
    mean n x rec, the same in every event. The sum is not negative binomial; it is replaced by the negative binomial with the same mean and variance:
    mean mu = mu_ev + mu_rec, variance mu + mu_ev^2 / kappa, i.e. shape kappa x (mu / mu_ev)^2 (capped at kmax, where it is Poisson to within 1e-6).
    rec = 0 gives negbin_sum's likelihood exactly (up to its large-count expansion). Summed look by look, constants in K dropped."""
    K = np.asarray(K, float)
    mu_e = pt.exp(logn + log_ev[ev])
    mu = mu_e + np.exp(logn) * rec[ev]
    k = pt.minimum(kappa * (mu / mu_e) ** 2, kmax)
    return (wt * (pt.gammaln(K + k) - pt.gammaln(k) + k * pt.log(k) + K * pt.log(mu) - (K + k) * pt.log(k + mu))).sum()


def negbin_rec_sum_fast(K, logn, log_ev, rec, ev, kappa, wt, kmax=1e6):
    """negbin_rec_sum with the same density, cheaper: log Gamma(K + k) - log Gamma(k) is exactly 0 for K = 0, so the gamma functions are evaluated only on looks with
    K > 0. Not used unless REC_FAST (checked against negbin_rec_sum at several points first)."""
    K = np.asarray(K, float)
    wt = np.asarray(wt, float) * np.ones(len(K))
    mu_e = pt.exp(logn + log_ev[ev])
    mu = mu_e + np.exp(logn) * rec[ev]
    k = pt.minimum(kappa * (mu / mu_e) ** 2, kmax)
    pos = np.flatnonzero(K > 0)
    gam = (wt[pos] * (pt.gammaln(K[pos] + k[pos]) - pt.gammaln(k[pos]))).sum()
    return gam + (wt * (k * pt.log(k) + K * pt.log(mu) - (K + k) * pt.log(k + mu))).sum()


def _gh(m=20):
    x, w = np.polynomial.hermite_e.hermegauss(m)
    return x, np.log(w / w.sum())


def negbin_rec_exact(K, logn, log_ev, rec, ev, kappa, wt, cut=500):
    """Variant 2 (17 Dec): the exact law of a look, K = event part + recurring part, event part ~ negative binomial (mean mu_ev, shape kappa), recurring part ~ Poisson(mu_rec):
    P(K) = sum over j = 0..K of NB(j) Pois(K - j). Exact for K <= cut: the sum is taken in blocks of looks with similar K (padded, so log-sum-exp needs no per-look loop; constants precomputed).
    For K > cut the sum is taken exactly over a window of the recurring count i (width 16 sqrt(K) + 32, about +-8 standard deviations) placed at the summand's peak
    (i = mu_rec / q, q = mu_ev / (kappa + mu_ev); the placement carries no gradient), plus the boundary j = 0..32 (event part near 0, where its spike sits for kappa < 1).
    Terms outside both are left out; checked against the full sum (exact_check.py). Full log pmf per look, weighted by wt."""
    K = np.asarray(K, float)
    wt = np.asarray(wt, float) * np.ones(len(K))
    mu_e = pt.exp(logn + log_ev[ev])
    mu_r = np.exp(logn) * rec[ev]
    lp = kappa * (pt.log(kappa) - pt.log(kappa + mu_e))  # log P(event part = 0)
    lq = pt.log(mu_e) - pt.log(kappa + mu_e)
    total = (wt[K == 0] * (lp - mu_r)[K == 0]).sum()
    tab = pt.gammaln(np.arange(cut + 1) + kappa) - pt.gammaln(kappa)
    lmr = pt.log(mu_r)
    edges, e_ = [1], 1
    while e_ <= cut:  # blocks of looks with similar K (25% steps), padded to the block's largest K: little padding, so little memory
        e_ = min(max(e_ + 1, int(np.ceil(e_ * 1.25))), cut + 1)
        edges.append(e_)
    for a, b in zip(edges[:-1], edges[1:]):
        i = np.flatnonzero((K >= a) & (K < b))
        if not len(i):
            continue
        w = int(K[i].max()) + 1
        j = np.arange(w)[None, :]
        Ki = K[i][:, None]
        ok = j <= Ki
        jj = np.where(ok, j, 0)
        cst = np.where(ok, -gammaln_np(jj + 1) - gammaln_np(np.where(ok, Ki - j, 0) + 1), -np.inf)  # constant part, -inf beyond K
        # sum_j NB(j) Pois(K - j) = exp(lp - mu_r + K log mu_r) x sum_j exp(tab[j] + cst + j (lq - log mu_r))
        inner = pt.logsumexp(tab[jj] + cst + jj * (lq[i] - lmr[i])[:, None], axis=1)
        total = total + (wt[i] * (inner + K[i] * lmr[i] + lp[i] - mu_r[i])).sum()
    i_all = np.flatnonzero(K > cut)
    if len(i_all):  # large counts: exact sum over a window of the recurring count i around the summand's peak, plus the last J event counts (j = K - i <= J)
        from pytensor.gradient import disconnected_grad

        q = mu_e / (kappa + mu_e)
        istar = disconnected_grad(pt.clip(mu_r / q, 0.0, np.inf))  # peak of Pois(i) NB(K - i): log(mu_r / i) = log q, for large K - i
        W_all = np.minimum(np.ceil(16 * np.sqrt(K) + 32), K + 1).astype(int)  # +-8 standard deviations of a Poisson as wide as K at most
        lo_w = 1
        while lo_w <= W_all.max():  # blocks of similar window width, padded
            hi_w = 2 * lo_w
            i = i_all[(W_all[i_all] >= lo_w) & (W_all[i_all] < hi_w)]
            lo_w = hi_w
            if not len(i):
                continue
            Wb = int(W_all[i].max())
            Ki = K[i][:, None]
            start = pt.cast(pt.clip(pt.floor(istar[i] - W_all[i] / 2.0), 0.0, K[i] + 1 - W_all[i]), "float64")[:, None]
            ii = start + np.arange(Wb)[None, :]
            inwin = np.arange(Wb)[None, :] < W_all[i][:, None]
            J = 32
            ib = Ki - np.arange(J + 1)[None, :]  # boundary: event part 0..J
            iu = pt.concatenate([ii, pt.as_tensor(np.maximum(ib, 0.0))], axis=1)
            keep = pt.concatenate([pt.as_tensor(inwin), pt.as_tensor(ib >= 0) & ((ib < start) | (ib >= start + W_all[i][:, None]))], axis=1)
            mm = Ki - iu
            lmr = pt.log(mu_r[i])[:, None]
            term = iu * lmr - mu_r[i][:, None] - pt.gammaln(iu + 1) + pt.gammaln(mm + kappa) - pt.gammaln(kappa) - pt.gammaln(mm + 1) + lp[i][:, None] + mm * lq[i][:, None]
            term = pt.where(keep, term, -np.inf)
            total = total + (wt[i] * pt.logsumexp(term, axis=1)).sum()
    return total


def _conv():
    from conv_op import negbin_rec_conv  # 17 Dec: the exact law look by look (custom operation, numba), REC_EXACT = "op"

    return negbin_rec_conv


def gammaln_np(x):
    from scipy.special import gammaln

    return gammaln(x)


MIX_MIN_LOOKS, MIX_NONZERO = 5, 0.9  # 18 Dec, stated in cc-status before any fit


def mixed_centred(g, d, seen):
    """Per seen district: True where its country is sampled centred. Rule (data only, no fit): over the country's districts with at least MIX_MIN_LOOKS looks, the
    median share of looks with any flooded pixel is at least MIX_NONZERO. Recurring water shows as looks that are almost never empty, and there each district's
    recurring share is pinned by its looks (centred form); elsewhere the shares carry little information (non-centred form). The number of looks alone does not
    separate the two (Thailand 18 per district, Cambodia 17, Philippines 44)."""
    n = len(g["c"])
    nd = np.bincount(g["ev_d"], minlength=n)
    fr = np.bincount(g["ev_d"], np.asarray(d["K_ev"]) > 0, n) / np.maximum(nd, 1)
    ok = np.zeros(g["C"], bool)
    for k in range(g["C"]):
        m = (g["c"] == k) & (nd >= MIX_MIN_LOOKS)
        ok[k] = bool(m.any() and np.median(fr[m]) >= MIX_NONZERO)
    return ok[g["c"][seen]]


def guide(g, Ktot, N, upos, seen, kappa=0.4, groups=8, info=1.0):
    """Guide for the seen districts: log of the (lightly smoothed) flooded share, and the rough variance of a log share given the number of looks, rounded into
    ``groups`` values. Only the sampler's path depends on this."""
    n = g["n_obs"][seen].astype(float)
    unit = np.bincount(upos, weights=Ktot) / np.bincount(upos, weights=N)
    sh = (Ktot + 2 * unit[upos] * N / n) / (N + 2 * N / n)
    sh = np.clip(sh, 1e-7, 0.95)
    mu = sh * N / n
    v = np.log((mu + kappa) / (n * mu * kappa) / info)
    edge = np.quantile(v, np.linspace(0, 1, groups + 1)[1:-1])
    b = np.searchsorted(edge, v)
    vals = np.array([np.exp(v[b == k].mean()) if (b == k).any() else 1.0 for k in range(groups)])
    return np.log(-np.log1p(-sh)), vals[b], b, vals


def build(g, d, *, recording_field: bool, use_tech=True, lam_in_emdat=True):
    """g: geometry dict (c, C, F, X, lon, lat, views, n_obs, unit, Lb). d: data dict (K, flood, tech, counts, income, di)."""
    c, C, n = g["c"], g["C"], len(g["c"])
    seen = np.flatnonzero(g["n_obs"] >= 1)
    units = np.unique(g["unit"][seen])
    upos = np.searchsorted(units, g["unit"][seen])
    N, Ks = g["views"][seen].astype(float), d["K"][seen].astype(float)
    Ktot, scale = Ks.sum(1), N.sum(1)
    back = np.full(n, -1)
    back[seen] = np.arange(len(seen))
    ev = back[g["ev_d"]]
    Nrel = N / scale[:, None]
    P, PR = ([(i, phi - phi.mean(0), w2) for i, (phi, w2) in ((np.flatnonzero(c == k), b(g["lon"][c == k], g["lat"][c == k])) for k in range(C))] for b in (fine_basis, basis))
    MF = len(P[0][2])
    cm = np.zeros((C, n))
    cm[c, np.arange(n)] = 1.0
    cm /= cm.sum(1, keepdims=True)

    def field(z, ell, parts=P):
        f = pt.zeros(n)
        for k, (i, phi, w2) in enumerate(parts):
            f = pt.set_subtensor(f[i], pt.dot(phi, spectral_weights(ell, w2, pt) * z[k]))
        return f

    with pm.Model() as model:
        # Same priors as before on total size sigma ~ HalfNormal(2.5) and smooth share rho, but the sampler moves along (noise size, rho): the data pin the noise
        # size, while sigma and rho traded off almost one for one (correlation 0.96 on simulated set 1). The second potential is the change-of-variable term.
        rho = pm.Beta("rho", 1.5, 1.5)
        noise = pm.HalfFlat("noise", initval=0.7)
        sigma = pm.Deterministic("sigma", noise / pt.sqrt(1 - rho))
        pm.Potential("size_prior", pm.logp(pm.HalfNormal.dist(2.5), sigma) - 0.5 * pt.log(1 - rho))
        smooth = sigma * pt.sqrt(rho)
        ell = pm.LogNormal("ell", np.log(0.3), 0.6)
        # slopes of the terrain curve: each landmass around a common shape (the height curve transfers across countries, 9 Dec); this also keeps poorly
        # informed slopes away from zero, where independent slopes mixed badly
        s_mean = pm.Normal("s_mean", np.log(0.7), 0.7, shape=g["Lb"].shape[2])
        s_sd = pm.HalfNormal("s_sd", 0.5)
        # Segments reached by under 5% of all pixel-views (high ground) are sampled as common slope + deviation, the others directly: same prior, but without data a
        # common slope and its 13 landmass slopes otherwise drag each other along (r-hat up to 1.04 in the first 16 simulated fits).
        few = np.array([(g["views"] * (g["Lb"][g["unit"]][:, :, j] > 0)).sum() for j in range(g["Lb"].shape[2])]) < 0.05 * g["views"].sum()
        e_s = pm.Normal("log_s", np.zeros(len(few)) + pt.where(few, 0.0, s_mean), pt.where(few, 1.0, s_sd), shape=(len(units), len(few)))
        s = pm.Deterministic("s", pt.exp(pt.where(few, s_mean + s_sd * e_s, e_s)))
        lb0 = low_bins(g)  # lowest occupied HAND bin per unit
        q = pt.exp(-pt.stack([pt.dot((g["Lb"][u] - (g["Lb"][u][lb0[u]][None, :] if LOW_BAND else 0.0)).astype(float), s[i]) for i, u in enumerate(units)]))
        # GUIDED SAMPLING of everything that enters the log rate linearly (country levels, covariate slopes, field weights, seen districts' rates).
        # Each seen district gets a guide value y_i (log rate suggested by its own satellite share, given the current terrain curve) with a fixed guide variance V_i.
        # The sampler moves standard normals e_*; from them the rates are computed as an exact draw from "prior x guide" (Gaussian formulas), and the two
        # potentials below put back the evidence of the guide and take the guide itself out again. So the guide shapes only the path of the sampler, never the
        # posterior: any y and any V > 0 give the same model. Reason: in simulated sets 7 and 21 the district noise is smaller than the satellite's error per
        # district, and sampling rates directly then gives a funnel (4-30 times fewer effective draws there than in other sets, whatever the sampler settings).
        # Satellite error field: log of (average event size over the district's looks), smooth over neighbours because one flood hits them together.
        A, evar, look_wt, model.shared = shared_error(g, d["K_ev"], end=d.get("shared_end"))
        err = pt.zeros(len(seen))
        size = pm.LogNormal("err_size", SIZE_MU, SIZE_SD or model.shared["log_sd"] / 2)  # SIZE_SD: see model_finalsize.py; multiplies the error's standard deviation, hence half of the log SD of its variance
        if sum(a.shape[1] for _, a in A):
            e_err = pm.Normal("e_err", 0.0, 1.0, shape=sum(a.shape[1] for _, a in A))
            at = 0
            for i, a in A:
                if a.shape[1]:
                    err = pt.set_subtensor(err[i], size * pt.dot(a, e_err[at : at + a.shape[1]]) - 0.5 * size**2 * evar[i])
                    at += a.shape[1]
        gap = np.flatnonzero(g["n_obs"] < 1)
        nF, nS = g["F"].shape[1], len(seen)
        e_z = pm.Normal("e_z", 0.0, 1.0, shape=(C, MF))
        e_level = pm.Normal("e_level", 0.0, 1.0, shape=C)
        e_beta = pm.Normal("e_beta", 0.0, 1.0, shape=nF)
        e_rate = pm.Normal("e_rate", 0.0, 1.0, shape=nS)
        y0, V, vbin, vals = guide(g, Ktot, scale, upos, seen, kappa=1 / max(model.shared["single"], 0.5), info=np.bincount(ev, look_wt, len(seen)) / np.maximum(np.bincount(ev, minlength=len(seen)), 1))
        if RECUR:  # recurring wet share per look of each seen district (see the docstring of model_recur.py)
            if REC_SPREAD != "country":
                rbar = pm.HalfNormal("rec_level", REC_SD, shape=C)  # country mean, in bins above the lowest band
            rlow = pm.Normal("rec_low", 0.0, 1.0, shape=C)  # log ratio, lowest band (HAND bins 0-1) against the other bins
            if REC_SPREAD != "country":
                rtau = pm.HalfNormal("rec_sd", 0.5)  # spread of districts around their country (log scale)
            if REC_SPREAD == "country":  # 19 Dec, see model_recurpc.py
                assert REC_CENTRED == "mixedfull"
                cen = mixed_centred(g, d, seen)
                ci, ni = np.flatnonzero(cen), np.flatnonzero(~cen)
                kc = np.unique(c[seen][ci]).astype(int)  # centred countries: their spread is pinned by their districts, so it is sampled directly; the others as standard normals
                kn = np.setdiff1d(np.arange(C), kc)
                model.rec_centred = [str(g["isos"][k]) for k in kc]
                mu0, mu_sd, om_sd = REC_SPREAD_PRIOR
                mu_t, om = pm.Normal("rec_sd_mid", mu0, mu_sd), pm.HalfNormal("rec_sd_between", om_sd)
                lt = pt.zeros(C)
                if len(kc):
                    lt = pt.set_subtensor(lt[kc], pm.Normal("log_rec_sd_c", mu_t, om, shape=len(kc)))
                if len(kn):
                    lt = pt.set_subtensor(lt[kn], mu_t + om * pm.Normal("e_rec_sd", 0.0, 1.0, shape=len(kn)))
                rtau = pm.Deterministic("rec_sd", pt.exp(lt))
                # Sampled: log of the country's MEDIAN share (mean level = median x exp(spread^2 / 2)). The prior stays on the mean level, HalfNormal(REC_SD), with its
                # Jacobian d mean / d log median = mean; so this changes the sampler's coordinates, not the model
                med = pm.Flat("rec_logmed", shape=C, initval=np.full(C, np.log(0.5 * REC_SD)))
                lbar = med + 0.5 * rtau**2
                rbar = pm.Deterministic("rec_level", pt.exp(lbar))
                pm.Potential("rec_level_prior", (pm.logp(pm.HalfNormal.dist(REC_SD), rbar) + lbar).sum())
                lf = pt.zeros(nS)  # log district share minus log mean level, as in the other forms
                if len(ci):
                    cc = c[seen][ci]
                    lf = pt.set_subtensor(lf[ci], pm.Normal("log_rec_d", med[cc], rtau[cc], shape=len(ci)) - lbar[cc])
                if len(ni):
                    cn = c[seen][ni]
                    lf = pt.set_subtensor(lf[ni], rtau[cn] * pm.Normal("e_r", 0.0, 1.0, shape=len(ni)) - 0.5 * rtau[cn] ** 2)
                dfac = pt.exp(lf)
            elif REC_CENTRED in ("mixed", "mixedfull"):  # 18 Dec: centred only in countries where looks are almost never empty (rule in mixed_centred(), fixed from the data before any fit)
                cen = mixed_centred(g, d, seen)
                ci, ni = np.flatnonzero(cen), np.flatnonzero(~cen)
                model.rec_centred = [str(g["isos"][k]) for k in np.unique(c[seen][ci])]
                lf = pt.zeros(nS)
                if len(ci):
                    if REC_CENTRED == "mixedfull":  # 18 Dec: log_rec_d is the district's log recurring share itself, centred on the country level as well as the spread.
                        # "mixed" left the level out: level and all district factors then move against each other (only their sum is pinned by the looks)
                        lr = pt.log(rbar[c[seen][ci]])
                        lf = pt.set_subtensor(lf[ci], pm.Normal("log_rec_d", lr - 0.5 * rtau**2, rtau, shape=len(ci)) - lr)
                    else:
                        lf = pt.set_subtensor(lf[ci], pm.Normal("log_rec_d", -0.5 * rtau**2, rtau, shape=len(ci)))
                if len(ni):
                    lf = pt.set_subtensor(lf[ni], rtau * pm.Normal("e_r", 0.0, 1.0, shape=len(ni)) - 0.5 * rtau**2)
                dfac = pt.exp(lf)
            elif REC_CENTRED:  # same model: log district factor ~ Normal(-rec_sd^2 / 2, rec_sd), sampled directly
                lrd = pm.Normal("log_rec_d", -0.5 * rtau**2, rtau, shape=nS)
                dfac = pt.exp(lrd)
            else:
                e_r = pm.Normal("e_r", 0.0, 1.0, shape=nS)
                dfac = pt.exp(rtau * e_r - 0.5 * rtau**2)
            lowm = np.arange(N.shape[1])[None, :] <= 1
            hrec = Nrel * (rbar[c[seen]] * dfac)[:, None] * pt.where(lowm, pt.exp(rlow[c[seen]])[:, None], 1.0)
            rs = pm.Deterministic("rec_share", hrec.sum(1))
            # guide only (the sampler's path, not the model): take the recurring share out of the observed share before reading a rate from it
            sh0 = 1 - np.exp(-np.exp(y0))
            y0 = pt.log(-pt.log1p(-pt.maximum(sh0 - rs, 0.1 * sh0)))
        y = y0 - pt.log((Nrel * q[upos]).sum(1)) - L0 - err
        model.guide_var = V
        Wb = 1.0 / (vals + noise**2)  # one weight per group of guide variance, so the cross-products below are fixed numbers
        W = Wb[vbin]
        Fs = 0.5 * g["F"][seen]
        gram = lambda a, b, idx: np.stack([(a * (vbin[idx] == v)[:, None]).T @ b for v in range(len(vals))])  # noqa: E731
        every = np.arange(nS)
        mix = lambda G: pt.tensordot(Wb, G, axes=1)  # noqa: E731
        S, r_b, parts, evid = np.eye(nF) + mix(gram(Fs, Fs, every)), pt.dot(Fs.T, W * y), [], 0.5 * pt.log(W).sum() - 0.5 * (W * y**2).sum()
        for k, (i, phi, w2) in enumerate(P):
            j = np.flatnonzero(c[seen] == k)
            if not len(j):
                parts.append(None)  # no satellite footprint in this country: level and weights keep their prior
                continue
            ph = np.column_stack([np.ones(len(j)), phi[np.searchsorted(i, seen[j])]])
            D = pt.concatenate([pt.stack([LSD]), spectral_weights(ell, w2, pt) * smooth])
            Lc = pt.linalg.cholesky(D[:, None] * mix(gram(ph, ph, j)) * D[None, :] + np.eye(MF + 1))
            h = pt.linalg.solve_triangular(Lc, D * pt.dot(ph.T, (W * y)[j]), lower=True)
            U = pt.linalg.solve_triangular(Lc, D[:, None] * mix(gram(ph, Fs[j], j)), lower=True)
            evid = evid + 0.5 * (h**2).sum() - pt.log(pt.diagonal(Lc)).sum()
            S, r_b = S - pt.dot(U.T, U), r_b - pt.dot(U.T, h)
            parts.append((Lc, h, U, j, ph, D))
        LS = pt.linalg.cholesky(S)
        hb = pt.linalg.solve_triangular(LS, r_b, lower=True)
        evid = evid + 0.5 * (hb**2).sum() - pt.log(pt.diagonal(LS)).sum()
        b_std = pt.linalg.solve_triangular(LS.T, hb + e_beta, lower=False)
        pred, zs = pt.dot(Fs, b_std), []
        for k, part in enumerate(parts):
            e = pt.concatenate([e_level[k : k + 1], e_z[k]])
            if part is None:
                zs.append(e)
                continue
            Lc, h, U, j, ph, D = part
            zs.append(pt.linalg.solve_triangular(Lc.T, h - pt.dot(U, b_std) + e, lower=False))
            pred = pt.inc_subtensor(pred[j], pt.dot(ph, D * zs[-1]))
        post = 1.0 / (1.0 / V + 1.0 / noise**2)
        dev = post * (y / V + pred / noise**2) + pt.sqrt(post) * e_rate  # log rate - L0
        ls = pm.Deterministic("log_lam_seen", dev + L0)
        pm.Potential("guide_evidence", evid)
        pm.Potential("guide_out", 0.5 * ((y - dev) ** 2 / V).sum())
        zs = pt.stack(zs)
        level = pm.Deterministic("level", L0 + LSD * zs[:, 0])
        z = pm.Deterministic("z", zs[:, 1:])
        beta = pm.Deterministic("beta", 0.5 * b_std)
        base = level[c] + pt.dot(g["F"], beta)
        ll = pt.zeros(n)
        ll = pt.set_subtensor(ll[seen], ls)
        # unseen districts: prediction + noise (they carry little data)
        ll = pt.set_subtensor(ll[gap], (base + smooth * field(z, ell))[gap] + noise * pm.Normal("e_gap", 0.0, 1.0, shape=len(gap)))
        ll = pm.Deterministic("log_lam", ll)
        if SAVE_PARTS:
            pm.Deterministic("err_seen", err)
            pm.Deterministic("pred_all", base + smooth * field(z, ell))

        # satellite
        if IDIO:  # single-look spread 1/kappa = part not shared + shared part (at0 x err_size^2); weight per look = full spread / spread left given the field
            sh = model.shared["shared"] * size**2
            idio = pm.LogNormal("idio", np.log(max(model.shared["single"] - model.shared["shared"], 0.05)), 1.0)
            kappa = pm.Deterministic("kappa", 1 / (idio + sh))
            look_wt = (1 / LAST_M1 + 1 / kappa) / (1 / LAST_M1 + idio)
        else:
            kappa = pm.LogNormal("kappa", np.log(0.4), 0.7)
        p = 1 - pt.exp(-pt.exp(ll[seen])[:, None] * q[upos])
        hit = Nrel * p
        share = hit.sum(1)
        if MIX:
            omega = pm.Beta("omega", 1.0, 19.0)  # stated in cc-status.md before the first fit; shrinks to plain gamma
            h = pm.Beta("h", 2.0, 3.0)
            pm.Potential("satellite", negbin_mix_sum(d["K_ev"], np.log(g["ev_n"]), pt.log(share) + err, ev, kappa, omega, h, wt=look_wt))
        elif RECUR:
            pm.Potential("satellite", (_conv() if REC_EXACT == "op" else negbin_rec_exact if REC_EXACT else negbin_rec_sum_fast if REC_FAST else negbin_rec_sum)(d["K_ev"], np.log(g["ev_n"]), pt.log(share) + err, rs, ev, kappa, wt=look_wt))
        else:
            pm.Potential("satellite", negbin_sum(d["K_ev"], np.log(g["ev_n"]), pt.log(share) + err, ev, kappa, wt=look_wt))
        pos = Ktot > 0
        w = Ks[pos] if BIN_WEIGHT is None else np.minimum(BIN_WEIGHT * g["n_obs"][seen], Ktot)[pos, None] * Ks[pos] / Ktot[pos, None]  # None: every flooded pixel counts once (model_curve1.py)
        if RECUR:  # split over height bins of event floods (weight exp(err), mean event size 1) and recurring water (weight 1), per look
            ee = pt.exp(err)[:, None]
            pm.Potential("curve", (w * pt.log(((ee * hit + hrec) / (ee * share[:, None] + rs[:, None]))[pos] + 1e-12)).sum())
        else:
            pm.Potential("curve", (w * pt.log(hit[pos] / share[pos, None] + 1e-12)).sum())

        # recording geography
        llc = ll - pt.dot(cm, ll)[c]
        rough = np.log((Ktot + 1.0) / (scale + 1.0 / np.maximum(Ktot.sum() / scale.sum(), 1e-6)))  # flooded share per look; only used to place the guide
        ll_rough = np.zeros(n)
        ll_rough[seen] = rough - (np.bincount(c[seen], rough, C) / np.maximum(np.bincount(c[seen], minlength=C), 1))[c[seen]]
        recording(g, d, llc, PR, recording_field=recording_field, use_tech=use_tech, lam_in_emdat=lam_in_emdat, ll_rough=ll_rough)

        # yearly counts
        Y = d["counts"].shape[1]
        total = pm.Normal("total", 0.5, 1.5, shape=C)
        ysd = pm.HalfNormal("year_sd", 0.3)
        step = pm.Normal("year_step", 0.0, 1.0, shape=Y - 1)
        walk = pt.concatenate([pt.zeros(1), pt.cumsum(ysd * step)])
        inc = pm.Normal("income_slope", 0.0, 0.5)
        pm.Poisson("yearly", pt.exp(total[:, None] + (walk - walk.mean())[None, :] + inc * d["income"]), observed=d["counts"])

        if d.get("di") is not None:
            di = d["di"]  # counts per province; prov: province number per district (-1 outside the country)
            m = np.flatnonzero(di["prov"] >= 0)
            S = np.zeros((len(di["counts"]), len(m)))
            S[di["prov"][m], np.arange(len(m))] = g["pop"][m]
            S /= S.sum(1, keepdims=True)
            b0 = pm.Normal("di_level", np.log(max(np.mean(di["counts"]), 0.5)), 1.0)
            bp = pm.Normal("di_pop", 0.0, 0.5)
            bl = pm.Normal("di_alpha", 0.0, 0.5)
            kd = pm.LogNormal("di_shape", 1.0, 0.7)
            mu = b0 + bp * di["logpop_z"] + bl * pt.dot(S, llc[m])
            pm.NegativeBinomial("desinventar", mu=pt.exp(mu), alpha=kd, observed=di["counts"])
    return model
