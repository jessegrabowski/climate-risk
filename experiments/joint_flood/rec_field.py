"""EM-DAT naming part of the joint flood model, with GUIDED SAMPLING of the recording field's weights (model_rec.py). The model is the one in model_wide.py, the sampler's path differs.

Why: in set 24 the size and reach of the recording field mixed poorly (r-hat 1.03, 171 effective draws). Saved draws show no trade-off between the two (correlation -0.06); what
moves slowly is the overall size, which has to change together with the 900 weights. Same cure as for the flood field: draw the weights exactly from "prior x Gaussian guide",
then put back the guide's evidence and take the guide out again. Any guide gives the same posterior; a good one only makes the sampler quick.

Guide: second-order expansion of the naming terms around their best fit (found once, with numpy, from the same event records), as a function of the field's weights; its centre moves
with the covariate slopes and the loading on flooding."""
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from model import spectral_weights


SAVE_NAMED = False  # 16 Dec: store each named event's log score (log share of its country's weight in the named units) per draw, for PSIS-LOO; no change to the density (fit_real.py)


def unions(records):
    return np.concatenate([np.full(len(u), i) for i, u in enumerate(records)]), np.concatenate(records)


def naming_parts(g, rec, rc, logw):
    """Gradient per district of sum_events log(named / country), country event counts and the weights normalised per country and per event."""
    c, C, n = g["c"], g["C"], len(g["c"])
    top = np.full(C, -np.inf)
    np.maximum.at(top, c, logw)
    w = np.exp(logw - top[c])
    p = w / np.bincount(c, w, C)[c]
    r, a = unions(rec)
    pe = w[a] / np.bincount(r, w[a], len(rec))[r]
    m = np.bincount(rc, minlength=C)
    return np.bincount(a, pe, n) - m[c] * p, m, p, (r, a, pe)


def make_guide(g, d, names, PR, ll_rough, sr=0.5, ell=0.35, steps=60):
    """Best fit of field + slopes + one loading per record type, then for every country: G (information on the weights), const and PH (how the centre moves with covariates)."""
    c, C, n = g["c"], g["C"], len(g["c"])
    MR = len(PR[0][2])
    R = np.column_stack([g["X"], ll_rough])
    nR, T = R.shape[1], len(names)
    Z = np.zeros((n, C * MR))
    for k, (i, phi, w2) in enumerate(PR):
        Z[np.ix_(i, np.arange(k * MR, (k + 1) * MR))] = phi * spectral_weights(ell, w2) * sr
    B = [np.column_stack([Z, *[R * 0.5 * (s == t) for s in range(T)]]) for t in range(T)]
    off = np.log(g["pop_rel"])

    def height(th):
        v = -0.5 * th @ th
        for t, nm in enumerate(names):
            (rec, rc), lw = d[nm], off + B[t] @ th
            r, a = unions(rec)
            v += np.log(np.bincount(r, np.exp(lw[a]), len(rec)) / np.bincount(c, np.exp(lw), C)[rc]).sum()
        return v

    th, best, last = np.zeros(C * MR + T * nR), -np.inf, np.inf
    best = height(th)
    for step in range(steps):
        grad, info = -th, np.eye(len(th))
        for t, nm in enumerate(names):  # curvature of the country part only: always positive, so every move points uphill
            gr, m, p, _ = naming_parts(g, *d[nm], off + B[t] @ th)
            grad = grad + B[t].T @ gr
            mean = np.zeros((C, len(th)))
            np.add.at(mean, c, p[:, None] * B[t])
            info = info + (B[t] * (m[c] * p)[:, None]).T @ B[t] - (mean * m[:, None]).T @ mean
        move = np.linalg.solve(info, grad)
        while (v := height(th + move)) < best and np.abs(move).max() > 1e-6:
            move = move / 2
        gain, last = v - best, float(np.abs(move).max())
        if gain <= 0:
            break
        th, best = th + move, v
        if gain < 1e-4:
            break
    out = [dict(G=np.zeros((MR, MR)), const=np.zeros(MR), PH=[]) for _ in range(C)]
    for t, nm in enumerate(names):
        rec, rc = d[nm]
        gr, m, p, (r, a, pe) = naming_parts(g, rec, rc, off + B[t] @ th)
        cov = R @ (0.5 * th[C * MR + t * nR : C * MR + (t + 1) * nR])
        for k, (i, phi, w2) in enumerate(PR):
            H = m[k] * (np.diag(p[i]) - np.outer(p[i], p[i]))
            pos = np.full(n, -1)
            pos[i] = np.arange(len(i))
            for e in np.flatnonzero(rc == k):
                u, q = pos[a[r == e]], pe[r == e]
                H[np.ix_(u, u)] -= np.diag(q) - np.outer(q, q)
            PH = phi.T @ H
            o = out[k]
            o["G"] += PH @ phi
            o["PH"].append(PH)
            o["const"] += phi.T @ gr[i] + PH @ cov[i]
    for k, (i, phi, w2) in enumerate(PR):
        val, vec = np.linalg.eigh(0.5 * (out[k]["G"] + out[k]["G"].T))
        out[k]["G"] = (vec * np.maximum(val, 0)) @ vec.T
        out[k]["const"] += out[k]["G"] @ (spectral_weights(ell, w2) * sr * th[k * MR : (k + 1) * MR])
    return out, dict(steps=step + 1, last_move=last, gain=float(gain))


def recording(g, d, llc, PR, *, recording_field=True, use_tech=True, lam_in_emdat=True, ll_rough=None, guided=True):
    """Adds the naming terms of floods and technological events to the open PyMC model. llc: log rate centred within countries."""
    c, C, n = g["c"], g["C"], len(g["c"])
    model = pm.modelcontext(None)
    names = ("flood", "tech") if use_tech else ("flood",)
    gam, ac = {}, {}
    for name in names:
        gam[name] = pm.Normal(f"gamma_{name}", 0.0, 0.5, shape=g["X"].shape[1])
        if lam_in_emdat:
            a0 = pm.Normal(f"alpha_{name}", 0.0, 0.5)
            asd = pm.HalfNormal(f"alpha_sd_{name}", 0.25)
            ac[name] = pm.Deterministic(f"alpha_c_{name}", a0 + asd * pm.Normal(f"alpha_z_{name}", 0, 1, shape=C))
    cov = {m: pt.dot(g["X"], gam[m]) + (ac[m][c] * llc if lam_in_emdat else 0.0) for m in names}
    rf = 0.0
    if recording_field:
        MR = len(PR[0][2])
        sr = pm.HalfNormal("sigma_rec", 0.7)
        lr = pm.LogNormal("ell_rec", np.log(0.35), 0.4)
        rf = pt.zeros(n)
        if guided:
            gd, model.rec_guide = make_guide(g, d, names, PR, ll_rough)
            e = pm.Normal("e_rec", 0.0, 1.0, shape=(C, MR))
            zs, evid, logdet = [], 0.0, 0.0
        else:
            z = pm.Normal("z_rec", 0.0, 1.0, shape=(C, MR))
        for k, (i, phi, w2) in enumerate(PR):
            D = sr * spectral_weights(lr, w2, pt)
            if guided:
                o = gd[k]
                b = o["const"] - sum(pt.dot(o["PH"][t], cov[m][i]) for t, m in enumerate(names))
                L = pt.linalg.cholesky(D[:, None] * o["G"] * D[None, :] + np.eye(MR))
                h = pt.linalg.solve_triangular(L, D * b, lower=True)
                zk = pt.linalg.solve_triangular(L.T, h + e[k], lower=False)
                w = D * zk
                logdet = logdet + pt.log(pt.diagonal(L)).sum()
                evid = evid + 0.5 * (h**2).sum() - pt.dot(b, w) + 0.5 * pt.dot(w, pt.dot(o["G"], w))
                zs.append(zk)
            else:
                w = D * z[k]
            rf = pt.set_subtensor(rf[i], pt.dot(phi, w))
        if guided:
            pm.Deterministic("z_rec", pt.stack(zs))
            model.rec_logdet = logdet
            pm.Potential("rec_guide", evid - logdet)
    for name in names:
        rec, rc = d[name]
        r, a = unions(rec)
        wt = pt.exp(np.log(g["pop_rel"]) + cov[name] + rf)
        tot = pt.inc_subtensor(pt.zeros(C)[c], wt)
        num = pt.inc_subtensor(pt.zeros(len(rec))[r], wt[a])
        lik = pt.log(num / tot[rc])
        if SAVE_NAMED:
            pm.Deterministic(f"lik_{name}", lik)
        pm.Potential(f"named_{name}", lik.sum())
