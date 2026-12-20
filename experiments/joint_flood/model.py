"""The joint flood model (task 13 Dec): one hidden flood rate per district, seen through several records. Used unchanged for simulated and real data.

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

BIN_WEIGHT = 20.0
M, CBOX = 10, 1.5


def basis(lon, lat, m=M, cbox=CBOX):
    """Sine basis on one country's centroids scaled to [-1, 1] by the longer half-side; returns (Phi, summed squared frequencies)."""
    cx, cy = (lon.max() + lon.min()) / 2, (lat.max() + lat.min()) / 2
    x, y = (lon - cx) * np.cos(np.deg2rad(cy)), lat - cy
    h = max(np.abs(x).max(), np.abs(y).max(), 1e-6)
    om = np.pi * np.arange(1, m + 1) / (2 * cbox)
    px = np.sin(om * (x[:, None] / h + cbox)) / np.sqrt(cbox)
    py = np.sin(om * (y[:, None] / h + cbox)) / np.sqrt(cbox)
    return (px[:, :, None] * py[:, None, :]).reshape(len(x), -1), (om[:, None] ** 2 + om[None, :] ** 2).ravel()


def centre(v, c):
    """Subtract the country mean (numpy, columns allowed)."""
    v = np.array(v, float)
    for k in np.unique(c):
        v[c == k] -= v[c == k].mean(0)
    return v


def spectral_weights(ell, w2, lib=np):
    """Square-root spectral weights of a squared-exponential field with variance 1."""
    return lib.sqrt(2 * np.pi * ell**2 * lib.exp(-0.5 * ell**2 * w2))


def negbin_sum(K, logn, log_share, ev, kappa, cut=100):
    """Summed negative-binomial log-likelihood over all looks (constants in K dropped), written so the costly gamma functions are needed only for small counts.

    For K > cut: log Gamma(K + kappa) = log Gamma(K) + kappa log K + kappa (kappa - 1) / (2K) + terms below 1e-4 per look, so their sum needs two stored numbers.
    """
    K = np.asarray(K, float)
    small, count = np.unique(K[K <= cut], return_counts=True)
    big = K[K > cut]
    gam = (count * pt.gammaln(small + kappa)).sum() - len(K) * pt.gammaln(kappa) + kappa * np.log(big).sum() + 0.5 * kappa * (kappa - 1) * (1 / big).sum()
    logmu = logn + log_share[ev]
    return gam + len(K) * kappa * pt.log(kappa) + (K * logmu).sum() - ((K + kappa) * pt.log(kappa + pt.exp(logmu))).sum()


def unions(records, n):
    """Flat index arrays for sums over named units: (record number, district)."""
    return np.concatenate([np.full(len(u), i) for i, u in enumerate(records)]), np.concatenate(records)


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
    P = [(np.flatnonzero(c == k), *basis(g["lon"][c == k], g["lat"][c == k])) for k in range(C)]
    P = [(i, phi - phi.mean(0), w2) for i, phi, w2 in P]
    cm = np.zeros((C, n))
    cm[c, np.arange(n)] = 1.0
    cm /= cm.sum(1, keepdims=True)

    def field(z, ell):
        f = pt.zeros(n)
        for k, (i, phi, w2) in enumerate(P):
            f = pt.set_subtensor(f[i], pt.dot(phi, spectral_weights(ell, w2, pt) * z[k]))
        return f

    with pm.Model() as model:
        level = pm.Normal("level", -3.0, 1.5, shape=C)
        beta = pm.Normal("beta", 0.0, 0.5, shape=g["F"].shape[1])
        # Same priors as before on total size sigma ~ HalfNormal(1.5) and smooth share rho, but the sampler moves along (noise size, rho): the data pin the noise
        # size, while sigma and rho traded off almost one for one (correlation 0.96 on simulated set 1). The second potential is the change-of-variable term.
        rho = pm.Beta("rho", 1.5, 1.5)
        noise = pm.HalfFlat("noise", initval=0.7)
        sigma = pm.Deterministic("sigma", noise / pt.sqrt(1 - rho))
        pm.Potential("size_prior", pm.logp(pm.HalfNormal.dist(1.5), sigma) - 0.5 * pt.log(1 - rho))
        smooth = sigma * pt.sqrt(rho)
        ell = pm.LogNormal("ell", np.log(0.35), 0.4)
        # Field weights z are drawn CONDITIONAL on the seen districts' rates (exact Gaussian formula, one 100 x 100 system per country), so they no longer have to
        # chase the rates and the size parameters. e_z are independent standard normals; z is computed from them. The model is unchanged.
        gap = np.flatnonzero(g["n_obs"] < 1)
        base = level[c] + pt.dot(g["F"], beta)
        ls = pm.Flat("log_lam_seen", shape=len(seen), initval=np.full(len(seen), -3.0))
        e_z = pm.Normal("e_z", 0.0, 1.0, shape=(C, M * M))
        resid = ls - base[seen]
        zs, lp = [], -0.5 * (resid**2).sum() / noise**2 - len(seen) * pt.log(noise)
        for k, (i, phi, w2) in enumerate(P):
            j = np.flatnonzero(c[seen] == k)
            if not len(j):
                zs.append(e_z[k])  # no satellite footprint in this country: the weights keep their prior
                continue
            ph = phi[np.searchsorted(i, seen[j])]
            sw = spectral_weights(ell, w2, pt) * smooth / noise
            A = sw[:, None] * (ph.T @ ph) * sw[None, :] + np.eye(M * M)
            Lc = pt.linalg.cholesky(A)
            h = pt.linalg.solve_triangular(Lc, sw * pt.dot(ph.T, resid[j]) / noise, lower=True)
            lp = lp + 0.5 * (h**2).sum() - pt.log(pt.diagonal(Lc)).sum()
            zs.append(pt.linalg.solve_triangular(Lc.T, h + e_z[k], lower=False))
        pm.Potential("rates_prior", lp)
        z = pm.Deterministic("z", pt.stack(zs))
        ll = pt.zeros(n)
        ll = pt.set_subtensor(ll[seen], ls)
        # unseen districts: prediction + noise (they carry little data)
        ll = pt.set_subtensor(ll[gap], (base + smooth * field(z, ell))[gap] + noise * pm.Normal("e_gap", 0.0, 1.0, shape=len(gap)))
        ll = pm.Deterministic("log_lam", ll)

        # satellite
        # slopes of the terrain curve: each landmass around a common shape (the height curve transfers across countries, 9 Dec); this also keeps poorly
        # informed slopes away from zero, where independent slopes mixed badly
        s_mean = pm.Normal("s_mean", np.log(0.7), 0.7, shape=g["Lb"].shape[2])
        s_sd = pm.HalfNormal("s_sd", 0.5)
        s = pm.Deterministic("s", pt.exp(pm.Normal("log_s", s_mean[None, :], s_sd, shape=(len(units), g["Lb"].shape[2]))))
        kappa = pm.LogNormal("kappa", np.log(0.4), 0.7)
        q = pt.exp(-pt.stack([pt.dot(g["Lb"][u].astype(float), s[i]) for i, u in enumerate(units)]))
        p = 1 - pt.exp(-pt.exp(ll[seen])[:, None] * q[upos])
        hit = Nrel * p
        share = hit.sum(1)
        pm.Potential("satellite", negbin_sum(d["K_ev"], np.log(g["ev_n"]) , pt.log(share), ev, kappa))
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
            rf = sr * field(zr, lr)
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
