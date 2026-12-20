"""Part 2 (10 Dec): the flood-level hierarchy for district flood intercepts, with and without a Gaussian-process (GP) district field, fitted by NUTS (nutpie)
on the cached district x HAND-bin tables (data/processed/gp_part2/units.npz, built by prep_units.py).

Model (per district d in unit u(d), country c(d); events are satellite footprints, bins are 40 HAND quantile bins):
    logit q_db = a_d - sum_j s_uj seg_j(x_b)          (monotone terrain curve s_u >= 0 per unit, as in the current layer)
    a_d = alpha_c + F_d beta + f_d + tau * e_d          (country effect, standardised district features, GP field, residual)
    K_db ~ Binomial(N_db, q_db) for districts with footprints (has), none for the others (they take the prior: gap districts).
Field f_d (variant ``field``): per country a Hilbert-space GP (HSGP, 12 x 12 basis, boundary factor 1.5) on centroids scaled to [-1, 1] by the country's larger half-extent,
squared-exponential kernel, lengthscale ell (relative, shared), amplitude sigma_f shared with a country multiplier m_c (log m_c ~ Normal(0, 0.5)), centred to sum to zero within the country.
Held-out districts (``--fold I`` of 5, random by district, fixed seed): their likelihood is dropped; their score is computed after sampling at e = 0 (the predicted intercept), averaged
over posterior draws, against the country-average intercept of the training districts. Usage (repo root, from the 7 GB fuse):
    pixi run python -I experiments/gp_part2/hier_fit.py VARIANT [--fold I] [--draws N] [--dry]     (VARIANT = field | nofield)
Outputs: results/2026-12-10-gp-district-field/part2/<run>.json, <run>_heldout.csv (fold runs), data/processed/gp_part2/<run>_posterior.nc
"""

import argparse
import json
import time

from pathlib import Path

import numpy as np
import pymc as pm
import pytensor.tensor as pt

SEED = 20261210
FOLDS, M, CBOX = 5, 12, 1.5
RES = Path("results/2026-12-10-gp-district-field/part2")
POST = Path("data/processed/gp_part2")


def load():
    z = dict(np.load(POST / "units.npz"))
    countries = sorted(set(z["country"].tolist()))
    z["cidx"] = np.array([countries.index(x) for x in z["country"]])
    z["countries"] = countries
    f = z["feats"].astype("float64")
    f = np.nan_to_num(f)
    ref = z["has"]
    f = (f - f[ref].mean(0)) / (f[ref].std(0) + 1e-9)
    for k in range(len(countries)):  # centre within country: alpha_c is the level at the country's mean features, beta the within-country effect (removes the alpha-beta ridge of the first fit)
        m = z["cidx"] == k
        f[m] -= f[m].mean(0)
    z["F"] = f
    return z


def folds(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, FOLDS, n)


def basis(lon, lat, m=M, cbox=CBOX):
    """HSGP basis on one country's centroids scaled to [-1, 1]; returns (Phi, sqrt eigenvalue-sum array, scale)."""
    cx, cy = (lon.max() + lon.min()) / 2, (lat.max() + lat.min()) / 2
    h = max((lon.max() - lon.min()) / 2, (lat.max() - lat.min()) / 2, 1e-6)
    x, y = (lon - cx) / h, (lat - cy) / h
    j = np.arange(1, m + 1)
    om = np.pi * j / (2 * cbox)
    px = np.sin(om[None, :] * (x[:, None] + cbox)) / np.sqrt(cbox)
    py = np.sin(om[None, :] * (y[:, None] + cbox)) / np.sqrt(cbox)
    phi = (px[:, :, None] * py[:, None, :]).reshape(len(x), -1)
    w2 = (om[:, None] ** 2 + om[None, :] ** 2).reshape(-1)
    return phi, w2


def build_model(z, field: bool, train: np.ndarray):
    n, C, U = len(z["unit"]), len(z["countries"]), z["Lb"].shape[0]
    Lb = z["Lb"].astype("float64")
    parts = {}
    if field:
        for k in range(C):
            idx = np.flatnonzero(z["cidx"] == k)
            phi, w2 = basis(z["lon"][idx], z["lat"][idx])
            phi = phi - phi.mean(0, keepdims=True)  # zero-sum within the country
            parts[k] = (idx, phi, w2)
    with pm.Model() as model:
        s = pm.HalfNormal("s", 2.0, shape=(U, Lb.shape[2]))
        alpha = pm.Normal("alpha", -2.0, 2.0, shape=C)
        beta = pm.Normal("beta", 0.0, 0.7, shape=z["F"].shape[1])
        tau = pm.HalfNormal("tau", 1.0)
        has_i, gap_i = np.flatnonzero(z["has"]), np.flatnonzero(~z["has"])
        mu = alpha[z["cidx"]] + pt.dot(z["F"], beta)
        if field:
            sigma_f = pm.HalfNormal("sigma_f", 1.0)
            ell = pm.LogNormal("ell", np.log(0.35), 0.4)
            log_m = pm.Normal("log_m", 0.0, 0.5, shape=C)
            f = pt.zeros(n)
            for k, (idx, phi, w2) in parts.items():
                zk = pm.Normal(f"z_{k}", 0.0, 1.0, shape=phi.shape[1])
                spec = pt.sqrt(2 * np.pi * ell**2 * pt.exp(-0.5 * ell**2 * w2))
                f = pt.set_subtensor(f[idx], sigma_f * pt.exp(log_m[k]) * pt.dot(phi, spec * zk))
            mu = mu + f
        # districts with footprints: centred (their data pin a_d far tighter than tau; the non-centred form gave r-hat 3 on alpha, beta, tau);
        # districts without: non-centred, they only carry the prior
        a_has = pm.Normal("a_has", mu[has_i], tau, shape=len(has_i))
        e = pm.Normal("e", 0.0, 1.0, shape=len(gap_i))
        a = pt.zeros(n)
        a = pt.set_subtensor(a[has_i], a_has)
        a = pt.set_subtensor(a[gap_i], mu[gap_i] + tau * e)
        sh = pt.stack([pt.dot(Lb[u], s[u]) for u in range(U)])  # (U, 40)
        eta = a[:, None] - sh[z["unit"]]
        w = train.astype("float64")
        ll = (w[:, None] * (z["flo"] * eta - z["obs"] * pt.softplus(eta))).sum()
        pm.Potential("binomial", ll)
    return model, parts


def intercept_draws(z, post, parts, field: bool, ndraw=400):
    """Draws of the district intercept a_d = alpha_c + F beta (+ f_d) + tau e_d and of its predicted part mu_d (e = 0), plus s draws; thinned to ``ndraw`` draws."""
    nd = post.sizes["draw"]  # thin before stacking (memory): ndraw/4 evenly spaced draws from each of the 4 chains
    ch = post.isel(draw=np.linspace(0, nd - 1, max(ndraw // post.sizes["chain"], 1)).astype(int)).stack(sample=("chain", "draw"))
    take = np.arange(ch.sizes["sample"])
    ndraw = len(take)
    g = lambda k: ch[k].values[..., take]  # noqa: E731
    s, alpha, beta, tau, e, a_has = g("s"), g("alpha"), g("beta"), g("tau"), g("e"), g("a_has")
    n = len(z["unit"])
    mu = alpha[z["cidx"], :] + z["F"] @ beta
    f = np.zeros((n, ndraw))
    if field:
        sigma_f, log_m, ell = g("sigma_f"), g("log_m"), g("ell")
        for k, (idx, phi, w2) in parts.items():
            zk = g(f"z_{k}")
            spec = np.sqrt(2 * np.pi * ell[None, :] ** 2 * np.exp(-0.5 * ell[None, :] ** 2 * w2[:, None]))
            f[idx] = (sigma_f * np.exp(log_m[k]))[None, :] * (phi @ (spec * zk))
        mu = mu + f
    a = np.zeros((n, ndraw))
    a[z["has"]] = a_has
    a[~z["has"]] = mu[~z["has"]] + tau[None, :] * e
    return a, mu, s, tau


def heldout_scores(z, post, parts, test: np.ndarray, field: bool, ndraw=400):
    """Per held-out district: mean over draws of the log-likelihood at e = 0 (model) and at the country-average training intercept (baseline)."""
    a_train, mu, s, tau = intercept_draws(z, post, parts, field, ndraw)
    n = len(z["unit"])
    train = ~test & z["has"]
    base = np.zeros((n, a_train.shape[1]))
    for k in range(len(z["countries"])):
        m = (z["cidx"] == k) & train
        wk = z["obs"][m].sum(1)
        base[z["cidx"] == k] = (a_train[m] * wk[:, None]).sum(0) / max(wk.sum(), 1) if m.any() else mu[z["cidx"] == k].mean(0)
    sh = np.stack([z["Lb"][u].astype("float64") @ s[u] for u in range(len(s))])  # (U, 40, draws)
    out = []
    for d in np.flatnonzero(test & z["has"]):
        shd = sh[z["unit"][d]]  # (40, draws)
        res = []
        for a in (mu[d], base[d]):
            eta = a[None, :] - shd
            res.append(float((z["flo"][d][:, None] * eta - z["obs"][d][:, None] * np.logaddexp(0, eta)).sum(0).mean()))
        out.append((int(d), z["country"][d], res[0], res[1], float(z["obs"][d].sum())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["field", "nofield"])
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    field = a.variant == "field"
    run = a.variant + (f"_fold{a.fold}" if a.fold is not None else "") + (f"_d{a.draws}" if a.draws != 1000 else "")
    RES.mkdir(parents=True, exist_ok=True)
    z = load()
    fold = folds(len(z["unit"]))
    test = (fold == a.fold) if a.fold is not None else np.zeros(len(fold), bool)
    train = z["has"] & ~test
    model, parts = build_model(z, field, train)
    info = dict(run=run, variant=a.variant, fold=a.fold, districts=int(len(fold)), train_districts=int(train.sum()), test_districts=int((test & z["has"]).sum()))
    if a.dry:
        print(info, "free parameters:", sum(int(np.size(v)) for v in model.initial_point().values()), "logp:", model.point_logps(), flush=True)
        return
    t0 = time.time()
    with model:
        fit = pm.sample(nuts_sampler="nutpie", chains=4, tune=a.draws, draws=a.draws, random_seed=SEED, progressbar=False,
                       initvals={"alpha": np.full(len(z["countries"]), -3.0), "s": np.full(z["Lb"].shape[:1] + z["Lb"].shape[2:], 0.3), "tau": 0.5})
    info["seconds"] = round(time.time() - t0)
    post = fit.posterior if hasattr(fit.posterior, "stack") else fit.posterior.to_dataset()
    import arviz as az

    names = ["tau", "alpha", "beta", "s"] + (["sigma_f", "ell", "log_m"] if field else [])
    summ = az.summary(post, var_names=names, kind="diagnostics")
    info["max_r_hat"] = float(np.nanmax(summ["r_hat"]))
    info["min_ess_bulk"] = float(np.nanmin(summ["ess_bulk"]))
    sd = fit.sample_stats["diverging"] if "diverging" in fit.sample_stats else None
    info["divergences"] = int(sd.sum()) if sd is not None else None
    if field:
        fp = az.summary(post, var_names=["sigma_f", "ell", "log_m"], kind="diagnostics")
        zs = [az.summary(post, var_names=[f"z_{k}"], kind="diagnostics") for k in parts]
        info["field_max_r_hat"] = float(max(fp["r_hat"].max(), *(x["r_hat"].max() for x in zs)))
        info["field_min_ess_bulk"] = float(min(fp["ess_bulk"].min(), *(x["ess_bulk"].min() for x in zs)))
        info["field_param_means"] = {k: float(post[k].mean()) for k in ("sigma_f", "ell")}
    info["tau_mean"] = float(post["tau"].mean())
    if a.fold is not None:
        import pandas as pd

        sc = heldout_scores(z, post, parts, test, field)
        pd.DataFrame(sc, columns=["row", "country", "score_model", "score_base", "pixel_events"]).to_csv(RES / f"{run}_heldout.csv", index=False)
    (RES / f"{run}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)
    try:
        post.astype("float32").to_netcdf(POST / f"{run}_posterior.nc")
        info["posterior_saved"] = True
    except Exception as err:  # noqa: BLE001
        info["posterior_saved"], info["posterior_error"] = False, repr(err)[:300]
    (RES / f"{run}.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
