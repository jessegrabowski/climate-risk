"""
Task 9 Dec, section 4: output deviation on growing-season drought hazards, pooled over countries, with the four pass rules.

Rows: country x year 1981-2023 with the outcome deviation (``outcomes.py``, ln(value / Theil-Sen trend)), hazards (``hazards.py``,
within-country z-scores, negative = drier) and groups (``groups.py``). 2024 is not used here (kept for the out-of-sample tests).
Model, all countries in one fit:
    y[c,t] ~ StudentT(nu=5, a[c] + year[t] + sum_k b[c,k] * h[c,t,k], sigma[c])
    year[t] ~ Normal(0, tau)                                         shared year effect (global shocks)
    b[c,k] = b_mu[k] + income[g(c),k] + aridity[r(c),k] + country[c,k]    partial pooling by income group, aridity tercile, country
    a, ln sigma partially pooled; all spreads HalfNormal. The Student-t (fixed 5 degrees of freedom) keeps war/statistics outliers
    from driving the slopes. Hazards are z-scores, so a drier-lowers-output slope is positive.
Hazard sets (fixed before the results; the first term is "this year's hazard"):
    spei3 [spei3_min]  spei6 [spei6_end]  spei12 [spei12_end]  soil [soil_min]
    spei6+24 [spei6_end, spei24_end]  spei6+36 [spei6_end, spei36_end]  spei6+lags [spei6_end, spei6_lag1, spei6_lag2]
Outcomes: O1, O4, O5 (main) for all sets; O2, O3 (diagnostics) for the sets spei6 and spei6+lags only.
Pass rules (fixed before the results; a set passes an outcome if all four hold; O5 is judged on rules 1-3 only):
    1  pooled slope of this year's hazard: 89% interval entirely above 0 (drier lowers output)
    2  placebo (next year's hazard in place of this year's, other terms unchanged): pooled slope 89% interval includes 0
    3  PSIS-LOO gain over the no-hazard model (same rows, same priors otherwise) at least 2 standard errors; the leave-one-year-out
       grouped version is reported beside it
    4  forecast: fit on 1981-2010 (frozen-trend deviations), log score of 2011-2023 (year effect integrated out as extra variance)
       better than the no-hazard model fitted the same way
Convergence flag ``trustworthy``: divergences at most 0.5% of the draws and max r-hat at most 1.01 over the fits of the row.
With seven sets, one passing set is weaker evidence than it looks; the pass table reports all of them.

Usage: ``pixi run python -I experiments/drought_output/model.py [only_outcome ...]`` (heavy: send the coordinator a line first)
Output: results/2026-12-09-drought-output/rules.csv (one row per outcome x set, written as each finishes; finished rows are skipped
on a rerun), slopes.csv (pooled, income-group and aridity slopes)
"""

import gc
import logging
import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl
import pymc as pm

from scipy.special import logsumexp
from scipy.stats import t as student

PROCESSED = Path("data/processed/drought_output")
RESULTS = Path("results/2026-12-09-drought-output")
FIT_YEARS = (1981, 2023)
FREEZE = 2010
NU = 5.0
SETS = {
    "spei3": ["spei3_min"],
    "spei6": ["spei6_end"],
    "spei12": ["spei12_end"],
    "soil": ["soil_min"],
    "spei6+24": ["spei6_end", "spei24_end"],
    "spei6+36": ["spei6_end", "spei36_end"],
    "spei6+lags": ["spei6_end", "spei6_lag1", "spei6_lag2"],
}
MAIN = ("o1", "o4", "o5")
DIAGNOSTIC = ("o2", "o3")
DIAGNOSTIC_SETS = ("spei6", "spei6+lags")
INCOME = ["low", "lower_middle", "upper_middle", "high"]
ARIDITY = ["arid", "middle", "humid"]
# 9 Dec: the first run (1000 draws, tune 1000, target_accept 0.95) diverged and mixed badly in many rows; 0.99 / tune 2000 removed the
# divergences on its two worst rows without changing the model.
SAMPLE = {"chains": 4, "draws": 1000, "tune": 2000, "target_accept": 0.99, "random_seed": 1, "progressbar": False}
_log = logging.getLogger("output_model")


def panel() -> pl.DataFrame:
    outcomes = pl.read_parquet(PROCESSED / "outcomes.parquet")
    hazards = pl.read_parquet(PROCESSED / "hazards.parquet").drop("aridity", "aridity_tercile")
    groups = pl.read_parquet(PROCESSED / "groups.parquet").drop_nulls("income_group")
    return (
        outcomes.join(hazards, on=["ISO", "year"], how="inner")
        .join(groups, on="ISO", how="inner")
        .filter(pl.col("year").is_between(*FIT_YEARS))
        .with_columns(pl.col(pl.Float64).fill_nan(None))
    )


def terms(hazard_set: str, placebo: bool) -> list[str]:
    """Columns of the set; for the placebo the first (this year's) term is replaced by next year's value."""
    cols = [f"z_{c}" for c in SETS[hazard_set]]
    return [f"{cols[0]}_next", *cols[1:]] if placebo else cols


def rows_for(df: pl.DataFrame, outcome: str, trend: str, hazard_set: str) -> pl.DataFrame:
    """Complete rows for this outcome and set (the same rows serve the set, its placebo and its no-hazard baseline)."""
    need = [f"{outcome}_{trend}", *terms(hazard_set, False), terms(hazard_set, True)[0]]
    return df.drop_nulls(need).sort("ISO", "year")


def build(df: pl.DataFrame, outcome: str, trend: str, columns: list[str] | None) -> pm.Model:
    iso, idx = np.unique(df["ISO"].to_numpy(), return_inverse=True)
    years, yidx = np.unique(df["year"].to_numpy(), return_inverse=True)
    first = df.group_by("ISO", maintain_order=False).first().sort("ISO")
    g = np.array([INCOME.index(x) for x in first["income_group"]])
    r = np.array([ARIDITY.index(x) for x in first["aridity_tercile"]])
    nc, ng, nr = len(iso), len(INCOME), len(ARIDITY)
    y = df[f"{outcome}_{trend}"].to_numpy()
    with pm.Model() as model:
        a_sd = pm.HalfNormal("a_sd", 0.05)
        a = pm.Normal("a", 0, a_sd, shape=nc)
        tau = pm.HalfNormal("tau", 0.05)
        # non-centred: with tau near 0 (herd stocks, smooth series) the centred form funnels and gave r-hat up to 1.9 on tau alone
        year = pm.Deterministic("year", tau * pm.Normal("year_z", 0, 1, shape=len(years)))
        s_m = pm.Normal("s_m", np.log(0.1), 0.7)
        s_sd = pm.HalfNormal("s_sd", 0.5)
        s_z = pm.Normal("s_z", 0, 1, shape=nc)
        sigma = pm.Deterministic("sigma", pm.math.exp(s_m + s_sd * s_z))
        mu = a[idx] + year[yidx]
        if columns:
            b_mu = pm.Normal("b_mu", 0, 0.1, shape=len(columns))
            sd_g = pm.HalfNormal("sd_income", 0.05, shape=len(columns))
            sd_r = pm.HalfNormal("sd_aridity", 0.05, shape=len(columns))
            sd_c = pm.HalfNormal("sd_country", 0.05, shape=len(columns))
            z_g = pm.Normal("z_income", 0, 1, shape=(ng, len(columns)))
            z_r = pm.Normal("z_aridity", 0, 1, shape=(nr, len(columns)))
            z_c = pm.Normal("z_country", 0, 1, shape=(nc, len(columns)))
            b = pm.Deterministic("b", b_mu + sd_g * z_g[g] + sd_r * z_r[r] + sd_c * z_c)
            h = np.column_stack([df[c].to_numpy() for c in columns])
            mu = mu + (b[idx] * h).sum(axis=1)
        pm.StudentT("y", nu=NU, mu=mu, sigma=sigma[idx], observed=y)
    return model


def fit(
    df: pl.DataFrame, outcome: str, trend: str, columns: list[str] | None, loglik: bool = False
) -> az.InferenceData:
    """Pointwise log-likelihood (large) is kept only where LOO needs it."""
    with build(df, outcome, trend, columns) as model:
        idata = pm.sample(**SAMPLE)
        if loglik:
            pm.compute_log_likelihood(idata, model=model, progressbar=False)
    names = ["a_sd", "tau", "sigma"] + (["b_mu", "sd_income", "sd_aridity", "sd_country"] if columns else [])
    idata.attrs["divergences"] = int(idata.sample_stats["diverging"].sum())
    idata.attrs["rhat"] = float(az.summary(idata, var_names=names)["r_hat"].max())
    slope_names = ["b_mu", "sd_income", "sd_aridity", "sd_country"]
    idata.attrs["rhat_slope"] = (
        float(az.summary(idata, var_names=slope_names)["r_hat"].max()) if columns else float("nan")
    )
    idata.attrs["countries"] = np.unique(df["ISO"].to_numpy())
    return idata


def interval(x: np.ndarray, prob: float = 0.89) -> tuple[float, float]:
    """Shortest interval holding ``prob`` of the draws (highest-density interval)."""
    x = np.sort(np.asarray(x).ravel())
    k = int(np.ceil(prob * len(x)))
    widths = x[k - 1 :] - x[: len(x) - k + 1]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + k - 1])


def draws(idata: az.InferenceData, name: str) -> np.ndarray:
    return idata.posterior[name].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()


def loo_gain(a: az.InferenceData, b: az.InferenceData, groups: np.ndarray | None = None) -> tuple[float, float]:
    """elpd(a) - elpd(b) and its SE; with ``groups`` the log-likelihoods are summed within groups first (grouped PSIS-LOO)."""
    ll = []
    for idata in (a, b):
        arr = idata.log_likelihood["y"].stack(s=("chain", "draw")).transpose("s", ...).to_numpy().astype("float32")
        if groups is not None:
            arr = np.stack([arr[:, groups == k].sum(axis=1) for k in np.unique(groups)], axis=1)
        d = az.from_dict({"posterior": {"x": np.zeros((1, arr.shape[0]))}, "log_likelihood": {"y": arr[None]}})
        ll.append(az.loo(d, pointwise=True))
    diff = np.asarray(ll[0].elpd_i) - np.asarray(ll[1].elpd_i)
    return float(diff.sum()), float(np.sqrt(len(diff) * diff.var()))


def log_score(idata: az.InferenceData, test: pl.DataFrame, outcome: str, columns: list[str] | None) -> float:
    """Summed log predictive density of ``test`` (countries seen in training) with the year effect integrated out."""
    seen = list(idata.attrs["countries"])
    test = test.filter(pl.col("ISO").is_in(seen)).sort("ISO", "year")
    idx = np.array([seen.index(x) for x in test["ISO"]])
    mu = draws(idata, "a")[:, idx]
    if columns:
        h = np.column_stack([test[c].to_numpy() for c in columns])
        mu = mu + (draws(idata, "b")[:, idx, :] * h[None]).sum(axis=2)
    scale = np.sqrt(draws(idata, "sigma")[:, idx] ** 2 + draws(idata, "tau")[:, None] ** 2)
    ll = student.logpdf(test[f"{outcome}_frozen"].to_numpy()[None, :], NU, loc=mu, scale=scale)
    return float((logsumexp(ll, axis=0) - np.log(ll.shape[0])).sum())


def evaluate(df: pl.DataFrame, outcome: str, hazard_set: str, cache: dict) -> tuple[dict, list[dict]]:
    """All four rules for one outcome and hazard set; ``cache`` keeps the no-hazard fits shared by sets with the same rows."""
    cols = terms(hazard_set, False)
    d = rows_for(df, outcome, "full", hazard_set)
    key = (outcome, d.height, int(d["year"].sum()), d["ISO"].n_unique())
    if ("full", *key) not in cache:
        cache[("full", *key)] = fit(d, outcome, "full", None, loglik=True)
    base = cache[("full", *key)]
    main = fit(d, outcome, "full", cols, loglik=True)
    placebo = fit(d, outcome, "full", terms(hazard_set, True))
    gain, se = loo_gain(main, base)
    gain_y, se_y = loo_gain(main, base, groups=d["year"].to_numpy())
    b = draws(main, "b_mu")
    pb = draws(placebo, "b_mu")
    lo, hi = interval(b[:, 0])
    plo, phi = interval(pb[:, 0])
    # forecast: frozen-trend deviations, fit to 1981-2010, score 2011-2023
    ft = rows_for(df, outcome, "frozen", hazard_set)
    train, test = ft.filter(pl.col("year") <= FREEZE), ft.filter(pl.col("year") > FREEZE)
    fkey = ("frozen", outcome, train.height, int(train["year"].sum()), train["ISO"].n_unique())
    if fkey not in cache:
        cache[fkey] = fit(train, outcome, "frozen", None)
    fbase = cache[fkey]
    fmain = fit(train, outcome, "frozen", cols)
    score, score_base = log_score(fmain, test, outcome, cols), log_score(fbase, test, outcome, None)
    row = {
        "outcome": outcome,
        "set": hazard_set,
        "n_obs": d.height,
        "n_countries": d["ISO"].n_unique(),
        "slope": float(b[:, 0].mean()),
        "slope_lo": lo,
        "slope_hi": hi,
        "placebo": float(pb[:, 0].mean()),
        "placebo_lo": plo,
        "placebo_hi": phi,
        "loo_gain": gain,
        "loo_se": se,
        "loo_gain_by_year": gain_y,
        "loo_se_by_year": se_y,
        "forecast_score": score,
        "forecast_base": score_base,
        "rule1": lo > 0,
        "rule2": plo <= 0 <= phi,
        "rule3": gain >= 2 * se,
        "rule4": score > score_base,
        "divergences": main.attrs["divergences"] + placebo.attrs["divergences"] + fmain.attrs["divergences"],
        "max_rhat_slope": max(main.attrs["rhat_slope"], placebo.attrs["rhat_slope"], fmain.attrs["rhat_slope"]),
        "max_rhat": max(main.attrs["rhat"], placebo.attrs["rhat"], fmain.attrs["rhat"], base.attrs["rhat"]),
    }
    row["trustworthy"] = row["divergences"] <= 0.005 * 3 * 4 * SAMPLE["draws"] and row["max_rhat"] <= 1.01
    rules = [row["rule1"], row["rule2"], row["rule3"]] + ([row["rule4"]] if outcome != "o5" else [])
    row["passes"] = all(rules)
    slopes = []
    for k, name in enumerate(SETS[hazard_set]):
        for label, arr in (("pooled", b[:, k]), ("placebo" if k == 0 else None, pb[:, k] if k == 0 else None)):
            if label:
                low, high = interval(arr)
                slopes.append(
                    {
                        "outcome": outcome,
                        "set": hazard_set,
                        "term": name,
                        "group": label,
                        "mean": float(arr.mean()),
                        "lo": low,
                        "hi": high,
                    }
                )
        bb = draws(main, "b")  # (draws, countries, terms)
        first = d.group_by("ISO").first().sort("ISO")
        for label, values in (
            ("income", first["income_group"].to_numpy()),
            ("aridity", first["aridity_tercile"].to_numpy()),
        ):
            for v in np.unique(values):
                arr = bb[:, values == v, k].mean(axis=1)
                low, high = interval(arr)
                slopes.append(
                    {
                        "outcome": outcome,
                        "set": hazard_set,
                        "term": name,
                        "group": f"{label}:{v}",
                        "mean": float(arr.mean()),
                        "lo": low,
                        "hi": high,
                    }
                )
    _log.info(
        "%s %s: slope %.3f (%.3f..%.3f) placebo %.3f loo %.1f/%.1f forecast %.1f vs %.1f -> %s",
        outcome,
        hazard_set,
        row["slope"],
        lo,
        hi,
        row["placebo"],
        gain,
        se,
        score,
        score_base,
        row["passes"],
    )
    return row, slopes


def todo() -> list[tuple[str, str]]:
    wanted = sys.argv[1:] or [*MAIN, *DIAGNOSTIC]
    jobs = [(o, s) for o in MAIN for s in SETS if o in wanted]
    return jobs + [(o, s) for o in DIAGNOSTIC for s in DIAGNOSTIC_SETS if o in wanted]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = panel()
    done = pl.read_csv(RESULTS / "rules.csv") if (RESULTS / "rules.csv").exists() else pl.DataFrame()
    finished = set(zip(done["outcome"], done["set"], strict=True)) if done.height else set()
    cache: dict = {}
    last = None
    for outcome, hazard_set in todo():
        if (outcome, hazard_set) in finished:
            continue
        if outcome != last:
            cache.clear()  # no-hazard fits (with their log-likelihoods) are only shared within an outcome
            last = outcome
        row, slopes = evaluate(df, outcome, hazard_set, cache)
        gc.collect()
        for name, rows in (("rules.csv", [row]), ("slopes.csv", slopes)):
            new = pl.DataFrame(rows)
            path = RESULTS / name
            (pl.concat([pl.read_csv(path), new], how="vertical_relaxed") if path.exists() else new).write_csv(path)


if __name__ == "__main__":
    main()
