"""WIDE VERSION, 14 Dec 2026: model_shared.py with the same structure, but priors and field resolution that reach values reported for real data:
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

from scipy.optimize import nnls

BIN_WEIGHT = 20.0
M, CBOX = 10, 1.5  # recording field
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
    gam = (np.bincount(inv, wt[lo]) * pt.gammaln(small + kappa)).sum() - wt.sum() * pt.gammaln(kappa) + kappa * (wb * np.log(big)).sum() + 0.5 * kappa * (kappa - 1) * (wb / big).sum()
    logmu = logn + log_share[ev]
    return gam + wt.sum() * kappa * pt.log(kappa) + (wt * K * logmu).sum() - (wt * (K + kappa) * pt.log(kappa + pt.exp(logmu))).sum()


def unions(records, n):
    """Flat index arrays for sums over named units: (record number, district)."""
    return np.concatenate([np.full(len(u), i) for i, u in enumerate(records)]), np.concatenate(records)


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
    amp, stretch, rng = curve(by_km), 1.0, np.random.default_rng(5)
    if end is not None:
        pick = rng.integers(0, len(groups), (boot, len(groups)))
        to = np.quantile([size_reach(curve(ratio(num[p], den[p]))) for p in pick], 0.055 if end == "low" else 0.945, axis=0)
        now = size_reach(amp)
        amp, stretch = amp * to[0] / max(now[0], 1e-12), to[1] / max(now[1], 1e-12)
    big = ok & (mu >= 20)
    z2 = z[big] ** 2 - 1 / mu[big]
    single = float(z2.sum() / ((nl[e_d[big]] - z2) / (nl[e_d[big]] - 1)).sum() - 1)  # spread of single looks beyond counting noise, = 1/kappa
    at0 = min(amp.sum(), 0.95 * single)
    amp = amp * at0 / max(amp.sum(), 1e-12)
    m1 = np.maximum(mu, 1e-3)
    wt = (1 / m1 + single) / (1 / m1 + single - at0)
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
    return A, var, wt, dict(end=end, reach_km=round(float(stretch * size_reach(amp)[1])), by_km=by_km.round(3).tolist(), shared=round(float(at0), 3), single=round(single, 3), error_sd=np.sqrt(np.quantile(var, [0.1, 0.5, 0.9])).round(3).tolist(), columns=int(sum(a.shape[1] for _, a in A)))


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
        q = pt.exp(-pt.stack([pt.dot(g["Lb"][u].astype(float), s[i]) for i, u in enumerate(units)]))
        # GUIDED SAMPLING of everything that enters the log rate linearly (country levels, covariate slopes, field weights, seen districts' rates).
        # Each seen district gets a guide value y_i (log rate suggested by its own satellite share, given the current terrain curve) with a fixed guide variance V_i.
        # The sampler moves standard normals e_*; from them the rates are computed as an exact draw from "prior x guide" (Gaussian formulas), and the two
        # potentials below put back the evidence of the guide and take the guide itself out again. So the guide shapes only the path of the sampler, never the
        # posterior: any y and any V > 0 give the same model. Reason: in simulated sets 7 and 21 the district noise is smaller than the satellite's error per
        # district, and sampling rates directly then gives a funnel (4-30 times fewer effective draws there than in other sets, whatever the sampler settings).
        # Satellite error field: log of (average event size over the district's looks), smooth over neighbours because one flood hits them together.
        A, evar, look_wt, model.shared = shared_error(g, d["K_ev"], end=d.get("shared_end"))
        err = pt.zeros(len(seen))
        if sum(a.shape[1] for _, a in A):
            e_err = pm.Normal("e_err", 0.0, 1.0, shape=sum(a.shape[1] for _, a in A))
            at = 0
            for i, a in A:
                if a.shape[1]:
                    err = pt.set_subtensor(err[i], pt.dot(a, e_err[at : at + a.shape[1]]) - 0.5 * evar[i])
                    at += a.shape[1]
        gap = np.flatnonzero(g["n_obs"] < 1)
        nF, nS = g["F"].shape[1], len(seen)
        e_z = pm.Normal("e_z", 0.0, 1.0, shape=(C, MF))
        e_level = pm.Normal("e_level", 0.0, 1.0, shape=C)
        e_beta = pm.Normal("e_beta", 0.0, 1.0, shape=nF)
        e_rate = pm.Normal("e_rate", 0.0, 1.0, shape=nS)
        y0, V, vbin, vals = guide(g, Ktot, scale, upos, seen, kappa=1 / max(model.shared["single"], 0.5), info=np.bincount(ev, look_wt, len(seen)) / np.maximum(np.bincount(ev, minlength=len(seen)), 1))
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

        # satellite
        kappa = pm.LogNormal("kappa", np.log(0.4), 0.7)
        p = 1 - pt.exp(-pt.exp(ll[seen])[:, None] * q[upos])
        hit = Nrel * p
        share = hit.sum(1)
        pm.Potential("satellite", negbin_sum(d["K_ev"], np.log(g["ev_n"]), pt.log(share) + err, ev, kappa, wt=look_wt))
        pos = Ktot > 0
        w = np.minimum(BIN_WEIGHT * g["n_obs"][seen], Ktot)[pos, None] * Ks[pos] / Ktot[pos, None]
        pm.Potential("curve", (w * pt.log(hit[pos] / share[pos, None] + 1e-12)).sum())

        # recording geography
        llc = ll - pt.dot(cm, ll)[c]
        rf = 0.0
        if recording_field:
            sr = pm.HalfNormal("sigma_rec", 0.7)
            lr = pm.LogNormal("ell_rec", np.log(0.35), 0.4)
            zr = pm.Normal("z_rec", 0.0, 1.0, shape=(C, M * M))
            rf = sr * field(zr, lr, PR)
        for name in ("flood", "tech") if use_tech else ("flood",):
            rec, rc = d[name]
            r, a = unions(rec, n)
            gam = pm.Normal(f"gamma_{name}", 0.0, 0.5, shape=g["X"].shape[1])
            logw = np.log(g["pop_rel"]) + pt.dot(g["X"], gam) + rf
            if lam_in_emdat:
                a0 = pm.Normal(f"alpha_{name}", 0.0, 0.5)
                asd = pm.HalfNormal(f"alpha_sd_{name}", 0.25)
                ac = pm.Deterministic(f"alpha_c_{name}", a0 + asd * pm.Normal(f"alpha_z_{name}", 0, 1, shape=C))
                logw = logw + ac[c] * llc
            wt = pt.exp(logw)
            tot = pt.zeros(C)
            tot = pt.inc_subtensor(tot[c], wt)
            num = pt.zeros(len(rec))
            num = pt.inc_subtensor(num[r], wt[a])
            pm.Potential(f"named_{name}", pt.log(num / tot[rc]).sum())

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
