"""
Pooling test, leave one country out (9 Dec 2026 night; prepares Jan's review of whether a larger pool, up to global, is worth it).

Question: does the district model that borrows across countries (``abs_prob_v2.py``, features -> district flood intercept a_d) predict the
districts of a country it has never seen, better than simply using the average of the other countries?

PASS RULE (fixed before running): for held-out country H, fit stage A and the pooled regression on the other three countries only; predict H's
district intercepts as features x beta + the mean of the three country effects. Score on H's observed pixel-event counts (binomial log score per
pixel-event, H's own terrain curve held fixed so only the district level differs). H passes when the feature prediction beats the 3-country
average (a weighted mean of the training countries' intercepts) with the 89% bootstrap-over-districts interval above 0. Larger pool is
supported when at least 3 of the 4 countries pass. Also reported, not part of the rule: gain over H's own country average (an oracle that
uses H's own data), a weighted R2 of H's fitted intercepts, and the same test with the JRC river-hazard district means as extra features.

Variance split (all four countries): weighted R2 of the fitted district intercepts from country effects only, features only, and both; and the
SD of the four country effects with and without features.

Usage (units and tag as for abs_prob_v2.py; a "country" holds all its units, e.g. the five Indonesian island groups): ``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/pooling_loco.py``
Output: results/2026-12-08-fine-flood/pooling-loco<tag>.csv, pooling-variance<tag>.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abs_prob_v2 as v2
import common as c

ISOS = v2.ISOS
COUNTRIES, NC, TAG = v2.COUNTRIES, v2.NC, v2.TAG  # run with the same --units and --tag as abs_prob_v2.py
OUT = v2.OUT


def jrc_features(iso, district):
    z = np.load(OUT / f"jrc_probability_{iso.lower()}{TAG}.npz")["p_jrc"]
    n = int(district.max()) + 1
    ok = np.isfinite(z) & (district > 0)
    cnt = np.maximum(np.bincount(district[ok], minlength=n), 1)
    return np.stack(
        [
            np.bincount(district[ok], weights=z[ok], minlength=n) / cnt,
            np.bincount(district[ok], weights=(z[ok] >= 0.01).astype("float64"), minlength=n) / cnt,
        ],
        axis=1,
    )


def wr2(y, yhat, w):
    ybar = np.average(y, weights=w)
    return 1 - np.average((y - yhat) ** 2, weights=w) / np.average((y - ybar) ** 2, weights=w)


def main() -> None:
    rng = np.random.default_rng(20261209)
    T = {iso: v2.build_tables(iso) for iso in ISOS}
    Lb, has, a_hat, s_hat, info = {}, {}, {}, {}, {}
    for iso in ISOS:
        t = T[iso]
        mids = t["xb"]
        knots = np.interp(v2.KNOT_Q, (np.arange(v2.B) + 0.5) / v2.B, mids)
        Lb[iso] = v2.seg_matrix(mids, knots)
        has[iso] = t["n_obs"] >= 1
        has[iso][0] = False
        D1 = t["obs"].shape[0]
        a0 = v2.fit_table(t["obs"], t["flo"], Lb[iso], np.zeros(D1), v2.TAU0, has[iso])
        mu = np.full(D1, float(np.average(a0[0][has[iso]], weights=t["obs"].sum(1)[has[iso]] + 1)))
        a_hat[iso], s_hat[iso] = v2.fit_table(t["obs"], t["flo"], Lb[iso], mu, v2.TAU0, has[iso], a0[0], a0[1])
        q = 1 / (1 + np.exp(-v2.eta_of(a_hat[iso], s_hat[iso], Lb[iso])))
        info[iso] = (t["obs"] * q * (1 - q)).sum(1)
    jr = {}
    for iso in ISOS:
        dist = np.load(OUT / f"flood_probability_v2_{iso.lower()}{TAG}.npz")["district"].astype(np.int32)
        jr[iso] = jrc_features(iso, dist)
    base_F = np.vstack([T[i]["feats"][1:] for i in ISOS])
    jrc_F = np.vstack([jr[i][1:] for i in ISOS])
    ctry = np.concatenate([np.full(len(T[i]["feats"]) - 1, COUNTRIES.index(i.split("_")[0])) for i in ISOS])
    meta = [(i, d) for i in ISOS for d in range(1, len(T[i]["feats"]))]
    a_all = np.concatenate([a_hat[i][1:] for i in ISOS])
    w_all = np.clip(np.concatenate([info[i][1:] for i in ISOS]), 0, None)
    w_all = np.minimum(w_all / w_all[w_all > 0].mean(), 10.0)
    has_all = np.concatenate([has[i][1:] for i in ISOS]) & (w_all > 0)

    rows = []
    for variant, F in (("district features", base_F), ("features + JRC hazard", np.hstack([base_F, jrc_F]))):
        p = F.shape[1]
        for k, name in enumerate(COUNTRIES):
            train = has_all & (ctry != k)
            test = np.flatnonzero(has_all & (ctry == k))
            if len(test) < 5:
                continue
            coef, std = v2.ridge_predict(F, ctry, a_all, w_all, train)
            pred = ((F - std[0]) / std[1]) @ coef[:p] + coef[p:][[j for j in range(NC) if j != k]].mean()
            base3 = float(np.average(a_all[train], weights=w_all[train]))
            own = float(np.average(a_all[test], weights=w_all[test]))
            per = []
            for g in test:
                unit, d = meta[g]
                t = T[unit]
                Nd, Kd = t["obs"][d], t["flo"][d]
                if Nd.sum() <= 0:
                    continue
                shape_eta = Lb[unit] @ s_hat[unit]

                def score(av):
                    eta = av - shape_eta
                    return float((Kd * eta - Nd * np.logaddexp(0, eta)).sum())

                per.append((score(pred[g]) - score(base3), score(pred[g]) - score(own), Nd.sum()))
            per = np.array(per)
            gain3 = per[:, 0].sum() / per[:, 2].sum()
            boots = [
                per[i, 0].sum() / per[i, 2].sum() for i in (rng.integers(0, len(per), len(per)) for _ in range(500))
            ]
            rows.append(
                dict(
                    variant=variant,
                    held_out=name,
                    districts=len(per),
                    gain_vs_other_countries_avg=float(gain3),
                    lo89=float(np.quantile(boots, 0.055)),
                    hi89=float(np.quantile(boots, 0.945)),
                    passes=bool(np.quantile(boots, 0.055) > 0),
                    gain_vs_own_country_avg=float(per[:, 1].sum() / per[:, 2].sum()),
                    weighted_r2_intercepts=float(wr2(a_all[test], pred[test], w_all[test])),
                )
            )
            print(rows[-1], flush=True)
    res = pl.DataFrame(rows)
    res.write_csv(c.RESULTS / f"pooling-loco{TAG}.csv")
    for variant in res["variant"].unique():
        sub = res.filter(pl.col("variant") == variant)
        print(variant, "countries passing:", int(sub["passes"].sum()), "of", sub.height, flush=True)

    var_rows = []
    for variant, F in (("district features", base_F), ("features + JRC hazard", np.hstack([base_F, jrc_F]))):
        p = F.shape[1]
        ok = has_all
        dummies = np.eye(NC)[ctry]
        mean_c = np.array(
            [
                np.average(a_all[ok & (ctry == k)], weights=w_all[ok & (ctry == k)])
                if (ok & (ctry == k)).any()
                else 0.0
                for k in range(NC)
            ]
        )
        r2_country = wr2(a_all[ok], (dummies @ mean_c)[ok], w_all[ok])
        coef, std = v2.ridge_predict(F, ctry, a_all, w_all, ok, lam_f=1.0, lam_c=1e-6)
        both = v2.predict(F, ctry, coef, std)
        r2_both = wr2(a_all[ok], both[ok], w_all[ok])
        Xf = (F - std[0]) / std[1]
        Xi = np.hstack([Xf, np.ones((len(Xf), 1))])
        beta = np.linalg.solve(
            Xi[ok].T @ (Xi[ok] * w_all[ok, None]) + np.diag([1.0] * p + [1e-6]), Xi[ok].T @ (w_all[ok] * a_all[ok])
        )
        r2_feat = wr2(a_all[ok], (Xi @ beta)[ok], w_all[ok])
        var_rows.append(
            dict(
                variant=variant,
                r2_country_only=float(r2_country),
                r2_features_only=float(r2_feat),
                r2_features_and_country=float(r2_both),
                country_effect_sd_without_features=float(np.std(mean_c)),
                country_effect_sd_with_features=float(np.std(coef[p:])),
            )
        )
        print(var_rows[-1], flush=True)
    pl.DataFrame(var_rows).write_csv(c.RESULTS / f"pooling-variance{TAG}.csv")


if __name__ == "__main__":
    main()
