"""
Absolute annual flood probability v2 for LAO, KHM, VNM, THA: fixes 2 and 3 of the 9 Dec night plan (fix 1 is the grey label in the maps).

Fix 2 (flexible monotone curve). Per event, the flooded chance of a pixel (given the event observed it) is
    logit q = a_d - sum_j s_j * seg_j(x),   x = log(1 + HAND),   s_j >= 0 (never rises with HAND, free to fall to about 0),
seg_j = clip(x - t_j, 0, t_{j+1} - t_j) on 11 segments between HAND quantiles; a_d a district intercept with a normal prior around mu_d (sd tau).
Fitted by binomial maximum likelihood on district x HAND-bin counts of pixel-events (events weight pixels equally; permanent and persistently
flooded pixels excluded as before). Annual p = 1 - exp(-lambda q), lambda = events / 19 years.
Fix 3 (borrowing). mu_d = district features x beta + country effect, pooled over the four countries (ridge, weights = information); it is the prior mean
for every district and the prediction for districts no footprint reached. tau = the residual SD of that regression. Checked by 5-fold
cross-validation by district against the country average (log score per pixel-event on held-out districts).
Uncertainty: DRAWS bootstrap resamples of events (refit with mu fixed), gamma draw of lambda, extra N(0, tau) noise on districts filled by prediction.
Footprint events and exclusion rules are those of ``absolute_probability_country.py``.

Usage: ``... abs_prob_v2.py [--units LAO,KHM,... --tag _n9 --tables-only]`` ; ``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/abs_prob_v2.py``
Output: data/processed/fine_flood/abs2_tables_<iso>.npz (cache), flood_probability_v2_<iso>.npz; results/2026-12-08-fine-flood/abs2-*.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import absolute_probability_country as apc
import common as c

OUT = apc.OUT


def _arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


ISOS = tuple(_arg("--units", "LAO,KHM,VNM,THA").split(","))  # units: countries, or island groups such as IDN_SUM
TAG = _arg("--tag", "")  # suffix of the output files ("" = the four-country run of 9 Dec)
COUNTRIES = sorted({u.split("_")[0] for u in ISOS})
NC = len(COUNTRIES)
B, J, DRAWS, FOLDS, SEED = 40, 11, 60, 5, 20261209
KNOT_Q = np.array([0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0])
TAU0 = 1.0
V1_TOP = {"KHM": 0.1458 / 0.1704, "VNM": 0.1786 / 0.1909, "THA": 0.0910 / 0.1036, "LAO": 0.0353 / 0.0403}
FEATURES = ["mean_x", "sd_x", "mean_slope", "stream_share", "mean_log_upstream", "mean_log_elev"]


def grids(iso):
    idx = np.load(OUT / f"pixel_index_{iso.lower()}.npz")
    district = idx["district"].astype(np.int32)
    ox, oy = idx["origin"]
    usable = np.isfinite(idx["index"]) & (district > 0)
    ter = np.load(OUT / ("laos_terrain_250m.npz" if iso == "LAO" else f"{iso.lower()}_terrain_250m.npz"))
    x = np.log1p(np.clip(np.where(usable, ter["hand_m"], np.nan), 0, None)).astype("float32")
    return district, usable, x, ter, float(ox), float(oy)


def build_tables(iso):
    gsw_file = OUT / f"gsw_occ_{iso.lower()}.npz"
    use_gsw = (
        "--gsw" in sys.argv and gsw_file.exists()
    )  # 10 Dec: mask pixels with JRC Global Surface Water occurrence >= 5% (salt flat / ephemeral lake), like permanent water
    cache = OUT / f"abs2_tables_{iso.lower()}{'_gsw' if use_gsw else ''}.npz"
    if cache.exists():
        return dict(np.load(cache))
    district, usable, x, ter, ox, oy = grids(iso)
    shape = district.shape
    n_district = int(district.max())
    events = {e["dfo"]: e for e in c.gfd_events()}
    o_pix = np.zeros(shape, dtype="int16")
    k_pix = np.zeros(shape, dtype="int16")
    perm = np.zeros(shape, dtype=bool)
    kept = []
    for dfo, e in events.items():
        band = apc.read_event(e["paths"], ox, oy, shape)
        if band is None:
            continue
        fl = band["flooded"]
        observed = np.isfinite(fl) & (band["clear_views"] > 0) & (band["jrc_perm_water"] != 1) & usable
        perm |= (band["jrc_perm_water"] == 1) & usable
        hit = observed & (fl > 0)
        if hit.sum() < apc.MIN_PIXELS:
            continue
        kept.append(dfo)
        o_pix += observed
        k_pix += hit
    persistent = (o_pix >= apc.PERSIST_MIN_OBS) & (k_pix >= apc.PERSIST_SHARE * np.maximum(o_pix, 1)) & usable
    if use_gsw:
        perm = perm | (np.load(gsw_file)["occ"] >= 5)
    use = usable & ~persistent & ~perm
    del o_pix, k_pix
    edges = np.quantile(x[use][::17], np.linspace(0, 1, B + 1))
    edges[0], edges[-1] = -1.0, 1e9
    bin_id = (np.searchsorted(edges, np.nan_to_num(x), side="right") - 1).clip(0, B - 1).astype("int8")
    cell = district.astype(np.int64) * B + bin_id
    n_cells = (n_district + 1) * B
    obs = np.zeros((len(kept), n_cells), dtype="float32")
    flo = np.zeros((len(kept), n_cells), dtype="float32")
    obs_d = np.zeros((len(kept), n_district + 1))
    for i, dfo in enumerate(kept):
        band = apc.read_event(events[dfo]["paths"], ox, oy, shape)
        fl = band["flooded"]
        observed = np.isfinite(fl) & (band["clear_views"] > 0) & use
        hit = observed & (fl > 0)
        obs[i] = np.bincount(cell[observed], minlength=n_cells)
        flo[i] = np.bincount(cell[hit], minlength=n_cells)
        obs_d[i] = np.bincount(district[observed], minlength=n_district + 1)
    use_d = np.bincount(district[use], minlength=n_district + 1)
    xb = np.bincount(bin_id[use], weights=x[use].astype("float64"), minlength=B) / np.maximum(
        np.bincount(bin_id[use], minlength=B), 1
    )
    n_obs = (obs_d >= apc.MIN_COVER * np.maximum(use_d, 1)[None, :]).sum(0)
    # district features from all usable pixels
    cnt = np.maximum(np.bincount(district[usable], minlength=n_district + 1), 1)

    def mean_of(v):
        return np.bincount(district[usable], weights=v[usable].astype("float64"), minlength=n_district + 1) / cnt

    mean_x = mean_of(x)
    sd_x = np.sqrt(np.maximum(mean_of(x**2) - mean_x**2, 0))
    stream = (ter["upstream_km2"] >= float(ter["stream_km2"])).astype("float32")
    feats = np.stack(
        [
            mean_x,
            sd_x,
            mean_of(np.nan_to_num(ter["slope_deg"])),
            mean_of(stream),
            mean_of(np.log1p(np.nan_to_num(ter["upstream_km2"]))),
            mean_of(np.log1p(np.clip(np.nan_to_num(ter["elevation_m"]), 0, None))),
        ],
        axis=1,
    )
    tables = dict(
        obs=obs.sum(0).reshape(n_district + 1, B),
        flo=flo.sum(0).reshape(n_district + 1, B),
        obs_e=obs.reshape(len(kept), n_district + 1, B),
        flo_e=flo.reshape(len(kept), n_district + 1, B),
        edges=edges,
        xb=xb,
        n_obs=n_obs,
        use_d=use_d,
        feats=feats,
        use=use.astype("uint8"),
        persistent_or_permanent=((persistent | perm) & usable).astype("uint8"),
        n_events=np.array(len(kept)),
    )
    np.savez_compressed(cache, **tables)
    print(iso, "tables built:", len(kept), "events", flush=True)
    return tables


def seg_matrix(x, knots):
    lo, hi = knots[:-1], knots[1:]
    return np.clip(x[..., None] - lo, 0, hi - lo).astype("float32")


def fit_table(N, K, Lb, mu, tau, has, a0=None, s0=None):
    D1 = N.shape[0]
    x0 = np.concatenate(
        [
            np.where(has, np.log(max(K.sum() / max(N.sum(), 1), 1e-6)), mu) if a0 is None else a0,
            np.full(J, 0.2) if s0 is None else s0,
        ]
    )

    def f(par):
        a, s = par[:D1], par[D1:]
        eta = a[:, None] - (Lb @ s)[None, :]
        ll = ((K * eta - N * np.logaddexp(0, eta)) * has[:, None]).sum()
        pen = ((a - mu) ** 2 / (2 * tau**2)).sum()
        r = (K - N / (1 + np.exp(-eta))) * has[:, None]
        return -(ll - pen), -np.concatenate([r.sum(1) - (a - mu) / tau**2, -(Lb.T @ r.sum(0))])

    res = minimize(
        f, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * D1 + [(0, None)] * J, options=dict(maxiter=400)
    )
    return res.x[:D1], res.x[D1:]


def eta_of(a, s, Lb):
    return a[:, None] - (Lb @ s)[None, :]


def ridge_predict(F, ctry, a, w, train, lam_f=1.0, lam_c=0.3):
    """Weighted ridge of a on standardised features and country dummies; returns coefficient vector and a standardiser."""
    mu_f, sd_f = F[train].mean(0), F[train].std(0) + 1e-9
    X = np.hstack([(F - mu_f) / sd_f, np.eye(NC)[ctry]])
    P = np.diag([lam_f] * F.shape[1] + [lam_c] * NC)
    W = w[train]
    coef = np.linalg.solve(X[train].T @ (X[train] * W[:, None]) + P, X[train].T @ (W * a[train]))
    return coef, (mu_f, sd_f)


def predict(F, ctry, coef, std):
    return np.hstack([(F - std[0]) / std[1], np.eye(NC)[ctry]]) @ coef


def main() -> None:
    rng = np.random.default_rng(SEED)
    T = {iso: build_tables(iso) for iso in ISOS}
    if "--tables-only" in sys.argv:
        return
    knots, Lb, edges_x, has = {}, {}, {}, {}
    for iso in ISOS:
        t = T[iso]
        mids = t["xb"]
        knots[iso] = np.interp(KNOT_Q, (np.arange(B) + 0.5) / B, mids)
        Lb[iso] = seg_matrix(mids, knots[iso])
        has[iso] = t["n_obs"] >= 1
        has[iso][0] = False
        edges_x[iso] = mids
    # stage A: per country, intercepts shrunk to the country mean
    a_hat, s_hat, info = {}, {}, {}
    for iso in ISOS:
        t = T[iso]
        D1 = t["obs"].shape[0]
        a0 = fit_table(t["obs"], t["flo"], Lb[iso], np.zeros(D1), TAU0, has[iso])
        mu = np.full(D1, float(np.average(a0[0][has[iso]], weights=t["obs"].sum(1)[has[iso]] + 1)))
        a_hat[iso], s_hat[iso] = fit_table(t["obs"], t["flo"], Lb[iso], mu, TAU0, has[iso], a0[0], a0[1])
        q = 1 / (1 + np.exp(-eta_of(a_hat[iso], s_hat[iso], Lb[iso])))
        info[iso] = (t["obs"] * q * (1 - q)).sum(1)
        print(
            iso,
            "stage A done; no-data districts",
            int((~has[iso][1:]).sum()),
            "slopes",
            np.round(s_hat[iso], 2).tolist(),
            flush=True,
        )
    # pooled regression over districts with data
    F = np.vstack([T[i]["feats"][1:] for i in ISOS])
    ctry = np.concatenate([np.full(len(T[i]["feats"]) - 1, COUNTRIES.index(i.split("_")[0])) for i in ISOS])
    uix = np.concatenate([np.full(len(T[i]["feats"]) - 1, k) for k, i in enumerate(ISOS)])
    a_all = np.concatenate([a_hat[i][1:] for i in ISOS])
    w_all = np.clip(np.concatenate([info[i][1:] for i in ISOS]), 0, None)
    w_all = w_all / w_all[w_all > 0].mean()
    has_all = np.concatenate([has[i][1:] for i in ISOS]) & (w_all > 0)
    w_all = np.minimum(w_all, 10.0)
    # cross-validation by district
    fold = rng.integers(0, FOLDS, len(a_all))
    cv = []
    for iso_k, iso in enumerate(ISOS):
        t = T[iso]
        sl = np.flatnonzero(uix == iso_k)
        c_k = COUNTRIES.index(iso.split("_")[0])
        base = {"d_model": 0.0, "d_country": 0.0, "n": 0.0}
        per_district = []
        for fo in range(FOLDS):
            train = has_all & (fold != fo)
            coef, std = ridge_predict(F, ctry, a_all, w_all, train)
            pred = predict(F, ctry, coef, std)
            for g in sl[(fold[sl] == fo) & has_all[sl]]:
                d = g - sl[0] + 1
                a_ctry = float(np.average(a_all[train & (ctry == c_k)], weights=w_all[train & (ctry == c_k)]))
                Nd, Kd = t["obs"][d], t["flo"][d]
                tot = Nd.sum()
                if tot <= 0:
                    continue

                def score(av):
                    eta = av - Lb[iso] @ s_hat[iso]
                    return float((Kd * eta - Nd * np.logaddexp(0, eta)).sum())

                per_district.append((score(pred[g]) - score(a_ctry), tot))
        pdv = np.array(per_district)
        gain = pdv[:, 0].sum() / pdv[:, 1].sum()
        boot = [(pdv[r, 0].sum() / pdv[r, 1].sum()) for r in (rng.integers(0, len(pdv), len(pdv)) for _ in range(500))]
        cv.append(
            dict(
                iso=iso,
                districts=len(pdv),
                gain_per_pixel_event=gain,
                lo89=float(np.quantile(boot, 0.055)),
                hi89=float(np.quantile(boot, 0.945)),
                passes=bool(gain > 0 and np.quantile(boot, 0.055) > 0),
            )
        )
        print(cv[-1], flush=True)
    pl.DataFrame(cv).write_csv(c.RESULTS / f"abs2-crossval{TAG}.csv")
    # final regression, residual SD, stage A with mu = prediction
    coef, std = ridge_predict(F, ctry, a_all, w_all, has_all)
    pred_all = predict(F, ctry, coef, std)
    resid = a_all - pred_all
    tau = float(np.clip(np.sqrt(np.average(resid[has_all] ** 2, weights=w_all[has_all])), 0.3, 2.0))
    print(
        "pooled regression residual sd (tau)",
        round(tau, 2),
        dict(zip(FEATURES, np.round(coef[: len(FEATURES)], 2).tolist())),
        "country",
        np.round(coef[len(FEATURES) :], 2).tolist(),
        flush=True,
    )
    pl.DataFrame(dict(term=FEATURES + [f"country_{i}" for i in COUNTRIES], coef=coef.tolist())).write_csv(
        c.RESULTS / f"abs2-pooled-regression{TAG}.csv"
    )
    summary, offset = [], 0
    for k, iso in enumerate(ISOS):
        t = T[iso]
        D1 = t["obs"].shape[0]
        mu = np.concatenate([[0.0], pred_all[offset : offset + D1 - 1]])
        offset += D1 - 1
        a_fin, s_fin = fit_table(t["obs"], t["flo"], Lb[iso], mu, tau, has[iso], a_hat[iso], s_hat[iso])
        lam_n = int(t["n_events"]) / apc.YEARS
        # reliability (in sample) on district x HAND-bin cells
        q = 1 / (1 + np.exp(-eta_of(a_fin, s_fin, Lb[iso])))
        N, Kc = t["obs"] * has[iso][:, None], t["flo"] * has[iso][:, None]
        qf, nf, kf = q.ravel(), N.ravel(), Kc.ravel()
        o = np.argsort(qf)
        cum = np.cumsum(nf[o]) / nf.sum()
        decile = np.minimum((cum * 10).astype(int), 9)
        rows = []
        for dd in range(10):
            m_ = o[decile == dd]
            rows.append(
                dict(
                    decile=dd + 1,
                    predicted=float((qf[m_] * nf[m_]).sum() / nf[m_].sum()),
                    observed=float(kf[m_].sum() / nf[m_].sum()),
                    flooded_pixel_events=float(kf[m_].sum()),
                    pixel_events=float(nf[m_].sum()),
                )
            )
        rel = pl.DataFrame(rows).with_columns((pl.col("predicted") / pl.col("observed")).alias("ratio"))
        rel.write_csv(c.RESULTS / f"abs2-calibration-{iso}{TAG}.csv")
        enough = rel.filter(pl.col("flooded_pixel_events") >= 100)
        ratios = enough["ratio"].to_numpy()
        top = float(rel["ratio"][9])
        print(
            iso,
            "ratio per decile",
            np.round(rel["ratio"].to_numpy(), 2).tolist(),
            "enough deciles",
            len(enough),
            flush=True,
        )
        # draws
        district, usable, x, ter, ox, oy = grids(iso)
        use = t["use"].astype(bool)
        flat = np.flatnonzero(use.ravel())
        dist = district.ravel()[flat]
        xf = x.ravel()[flat]
        row = flat // district.shape[1]
        cell_km2 = ((c.STEP * 111.32) ** 2 * np.cos(np.radians(oy - (row + 0.5) * c.STEP))).astype("float32")
        a_draw = np.empty((DRAWS, D1))
        s_draw = np.empty((DRAWS, J))
        lam = rng.gamma(int(t["n_events"]), 1.0 / apc.YEARS, DRAWS)
        ne = int(t["n_events"])
        for r in range(DRAWS):
            ev = rng.integers(0, ne, ne)
            ar, sr = fit_table(t["obs_e"][ev].sum(0), t["flo_e"][ev].sum(0), Lb[iso], mu, tau, has[iso], a_fin, s_fin)
            fill = ~has[iso]
            ar[fill] = mu[fill] + tau * rng.standard_normal(fill.sum())
            a_draw[r], s_draw[r] = ar, sr
        med, lo, hi = (np.empty(len(flat), dtype="float32") for _ in range(3))
        mean_sum = np.zeros((DRAWS, D1))
        total = np.zeros(DRAWS)
        for a0_ in range(0, len(flat), 400_000):
            sl = slice(a0_, a0_ + 400_000)
            Ls = seg_matrix(xf[sl], knots[iso])
            shape_part = Ls @ s_draw.T  # (n, DRAWS)
            eta = a_draw[:, dist[sl]].T - shape_part
            p = (1.0 - np.exp(-lam[None, :] / (1.0 + np.exp(-eta)) * 1.0)).astype("float32")
            lo[sl], med[sl], hi[sl] = np.quantile(p, [0.055, 0.5, 0.945], axis=1)
            for r in range(DRAWS):
                mean_sum[r] += np.bincount(dist[sl], weights=p[:, r], minlength=D1)
                total[r] += float((p[:, r] * cell_km2[sl]).sum())
        count = np.maximum(np.bincount(dist, minlength=D1), 1)
        status = np.zeros(district.shape, dtype="uint8")
        d_status = np.where(has[iso], 1, np.where(cv[k]["passes"], 2, 3)).astype("uint8")
        status.ravel()[flat] = d_status[dist]
        grid = {}
        for name, v in (("p_median", med), ("p_lo89", lo), ("p_hi89", hi)):
            g = np.full(district.shape, np.nan, dtype="float32")
            g.ravel()[flat] = v
            grid[name] = g
        np.savez_compressed(
            OUT / f"flood_probability_v2_{iso.lower()}{TAG}.npz",
            origin=np.array([ox, oy]),
            step=c.STEP,
            district=district,
            status=status,
            persistent_or_permanent=t["persistent_or_permanent"],
            note="annual probability under water in a satellite-visible flood (lower bound), v2 monotone curve; status 1 observed, 2 modelled from features, 3 no data",
            **grid,
        )
        pl.DataFrame(
            dict(
                district=np.arange(1, D1),
                status=d_status[1:],
                events_observed=t["n_obs"][1:],
                intercept=a_fin[1:],
                prior_mean=mu[1:],
                annual_mean_p=np.median(mean_sum[:, 1:] / count[1:], axis=0),
            )
        ).write_csv(c.RESULTS / f"abs2-districts-{iso}{TAG}.csv")
        summary.append(
            dict(
                iso=iso,
                events=ne,
                no_data_districts=int(((t["use_d"][1:] > 0) & ~has[iso][1:]).sum()),
                filled_by_model=bool(cv[k]["passes"]),
                tau=tau,
                min_ratio=float(ratios.min()) if len(ratios) else float("nan"),
                max_ratio=float(ratios.max()) if len(ratios) else float("nan"),
                deciles_checked=len(enough),
                top_ratio=top,
                top_ratio_v1=V1_TOP.get(iso, float("nan")),
                pass_ratio_band=bool(len(ratios) and (ratios >= 0.5).all() and (ratios <= 2).all()),
                pass_top=bool(
                    (top >= V1_TOP[iso] - 1e-9 or abs(top - 1) <= abs(V1_TOP[iso] - 1))
                    if iso in V1_TOP
                    else 0.5 <= top <= 2
                ),
                flooded_km2_median=float(np.median(total)),
                flooded_km2_lo89=float(np.quantile(total, 0.055)),
                flooded_km2_hi89=float(np.quantile(total, 0.945)),
                p_median=float(np.median(med)),
                p_p99=float(np.quantile(med, 0.99)),
            )
        )
        print(summary[-1], flush=True)
        pl.DataFrame(summary).write_csv(c.RESULTS / f"abs2-summary{TAG}.csv")


if __name__ == "__main__":
    main()
