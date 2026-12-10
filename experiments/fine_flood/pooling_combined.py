"""
Fifteen-country pooling test with country-level predictors (10 Dec 2026). Definitions and pass criteria were written into
results/2026-12-08-fine-flood/summary-north-africa-iberia-2026-12-10.md BEFORE this ran. Units and the 15 countries as there.
Output: pooling-combined.csv (per held-out country and variant) and pooling-combined-summary.csv (per variant: countries with R2 > 0, country-effect SD).
Usage: ``pixi run python -I experiments/fine_flood/pooling_combined.py``  (no --units; the 23 fitted units are listed below)
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.argv = [
    sys.argv[0],
    "--units",
    "LAO,KHM,VNM,THA,MMR,MYS,PHL,IDN_SUM,IDN_KAL,IDN_SUL,IDN_JAV,IDN_PAP,TUN,MAR,ESP_MAIN,ESP_CAN,PRT_MAIN,PRT_MAD,EGY,DZA_W,DZA_E,SDN_N,SDN_S",
]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import abs_prob_v2 as v2  # noqa: E402
import common as c  # noqa: E402

from pooling_loco import wr2  # noqa: E402

PRED = ["ln_annual_precip", "ln_gdp_pc", "view_share"]
VARIANTS = {
    "none (mean of other countries)": [],
    "precipitation": ["ln_annual_precip"],
    "GDP per head": ["ln_gdp_pc"],
    "view share": ["view_share"],
    "all three": PRED,
}


def stage_a(T, ISOS):
    Lb, has, a_hat, s_hat, info = {}, {}, {}, {}, {}
    for iso in ISOS:
        t = T[iso]
        knots = np.interp(v2.KNOT_Q, (np.arange(v2.B) + 0.5) / v2.B, t["xb"])
        Lb[iso] = v2.seg_matrix(t["xb"], knots)
        has[iso] = t["n_obs"] >= 1
        has[iso][0] = False
        D1 = t["obs"].shape[0]
        a0 = v2.fit_table(t["obs"], t["flo"], Lb[iso], np.zeros(D1), v2.TAU0, has[iso])
        mu = np.full(D1, float(np.average(a0[0][has[iso]], weights=t["obs"].sum(1)[has[iso]] + 1)))
        a_hat[iso], s_hat[iso] = v2.fit_table(t["obs"], t["flo"], Lb[iso], mu, v2.TAU0, has[iso], a0[0], a0[1])
        q = 1 / (1 + np.exp(-v2.eta_of(a_hat[iso], s_hat[iso], Lb[iso])))
        info[iso] = (t["obs"] * q * (1 - q)).sum(1)
    return Lb, has, a_hat, s_hat, info


def second_stage(P_train, e_train, P_test, lam=1.0):
    """Ridge of training-country effects on standardised predictors; prediction for the held-out country."""
    mu, sd = P_train.mean(0), P_train.std(0) + 1e-9
    X = (P_train - mu) / sd
    beta = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ (e_train - e_train.mean()))
    return e_train.mean() + ((P_test - mu) / sd) @ beta


def main() -> None:
    rng = np.random.default_rng(20261210)
    ISOS, COUNTRIES, NC = v2.ISOS, v2.COUNTRIES, v2.NC
    T = {iso: v2.build_tables(iso) for iso in ISOS}
    Lb, has, a_hat, s_hat, info = stage_a(T, ISOS)
    cp = pl.read_csv(c.RESULTS / "country_predictors.csv")
    Pall = np.array([[cp.filter(pl.col("iso") == k)[col][0] for col in PRED] for k in COUNTRIES])
    F = np.vstack([T[i]["feats"][1:] for i in ISOS])
    ctry = np.concatenate([np.full(len(T[i]["feats"]) - 1, COUNTRIES.index(i.split("_")[0])) for i in ISOS])
    meta = [(i, d) for i in ISOS for d in range(1, len(T[i]["feats"]))]
    a_all = np.concatenate([a_hat[i][1:] for i in ISOS])
    w_all = np.clip(np.concatenate([info[i][1:] for i in ISOS]), 0, None)
    w_all = np.minimum(w_all / w_all[w_all > 0].mean(), 10.0)
    ok = np.concatenate([has[i][1:] for i in ISOS]) & (w_all > 0)
    present = [k for k in range(NC) if (ok & (ctry == k)).sum() >= 5]
    print("countries", [COUNTRIES[k] for k in present], flush=True)
    p = F.shape[1]
    rows, eff_loo = [], {name: [] for name in VARIANTS}
    for k in present:
        train = ok & (ctry != k)
        test = np.flatnonzero(ok & (ctry == k))
        coef, std = v2.ridge_predict(F, ctry, a_all, w_all, train, lam_f=1.0, lam_c=1e-6)
        eff = coef[p:]  # country effects; the held-out country's own entry is not used
        train_c = [j for j in present if j != k]
        base_part = ((F - std[0]) / std[1]) @ coef[:p]
        for name, cols in VARIANTS.items():
            idx = [PRED.index(cn) for cn in cols]
            effect = (
                float(np.mean(eff[train_c]))
                if not idx
                else float(second_stage(Pall[train_c][:, idx], eff[train_c], Pall[[k]][:, idx])[0])
            )
            eff_loo[name].append((k, effect - eff[k]))  # placeholder, replaced below by the fully fitted effect
            pred = base_part + effect
            base3 = float(np.average(a_all[train], weights=w_all[train]))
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

                per.append((score(pred[g]) - score(base3), Nd.sum()))
            per = np.array(per)
            rows.append(
                dict(
                    held_out=COUNTRIES[k],
                    variant=name,
                    districts=len(per),
                    gain_vs_other_countries_avg=float(per[:, 0].sum() / per[:, 1].sum()),
                    weighted_r2_intercepts=float(wr2(a_all[test], pred[test], w_all[test])),
                )
            )
        print(COUNTRIES[k], [round(r["weighted_r2_intercepts"], 2) for r in rows[-len(VARIANTS) :]], flush=True)
    res = pl.DataFrame(rows)
    res.write_csv(c.RESULTS / "pooling-combined.csv")
    # country effects from the full fit (all countries), then their leave-one-country-out residual SD
    coef, std = v2.ridge_predict(F, ctry, a_all, w_all, ok, lam_f=1.0, lam_c=1e-6)
    eff = coef[p:]
    pr = np.array(present)
    out = []
    for name, cols in VARIANTS.items():
        idx = [PRED.index(cn) for cn in cols]
        sub = res.filter(pl.col("variant") == name)
        if idx:
            resid = np.array(
                [
                    eff[k]
                    - float(
                        second_stage(
                            Pall[[j for j in pr if j != k]][:, idx], eff[[j for j in pr if j != k]], Pall[[k]][:, idx]
                        )[0]
                    )
                    for k in pr
                ]
            )
        else:
            resid = np.array([eff[k] - float(np.mean(eff[[j for j in pr if j != k]])) for k in pr])
        out.append(
            dict(
                variant=name,
                countries=len(pr),
                countries_r2_above_0=int((sub["weighted_r2_intercepts"] > 0).sum()),
                median_r2=float(sub["weighted_r2_intercepts"].median()),
                country_effect_sd_loo_residual=float(resid.std()),
                country_effect_sd_all=float(eff[pr].std()),
                gain_positive_countries=int((sub["gain_vs_other_countries_avg"] > 0).sum()),
            )
        )
        print(out[-1], flush=True)
    pl.DataFrame(out).write_csv(c.RESULTS / "pooling-combined-summary.csv")


if __name__ == "__main__":
    main()
