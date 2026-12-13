"""
Track B3 model and pass rules (plan: PGR/drought-output-track-b-plan-2026-12-10.md, fixed before any run). Data: ``b3_data.py``.

Model, all countries in one fit, per outcome (fit years 1986-2023):
    y[c,t] ~ StudentT(5, a[c] + year[t] + b_s[c] s[c,t] + b_d[c] d[c,t], sigma[c])
    b_k[c] = b_mu[k] + beta_arid[k] arid_z[c] + beta_irr[k] irr_z[c] + income[g(c),k] + country[c,k]
s = SPEI-6 ending at the main cereal's harvest month, d = max(0, -1 - s). The identified pooled slope is the average of b_k over countries
(reported as ``avg``; b_mu reported beside it). A drought-lowers-output effect is a positive s slope and a negative d slope.
Outcomes: y_cer_trail (main, the verdict), y_cer_growth, y_o1_trail, y_o4_trail.
Rules, per outcome (all four to pass):
    1  average hinge (d) slope: 89% interval entirely below 0
    2  placebo (next year's s and d): average hinge slope 89% interval includes 0
    3  PSIS-LOO gain over the no-hazard model at least 2 standard errors
    4  fit on years up to 2010, log score of 2011-2023 (year effect integrated out) beats the no-hazard model fitted the same way
Morocco check (y_cer_trail, y_o1_trail, y_o4_trail): refit without Morocco 2019 onwards, 89% predictive interval for 2019-2024; the
recorded 2022 value inside the interval.
Convergence flag: slope r-hat (b_mu, covariate slopes, group spreads and the average slopes) at most 1.01.

Every fit is saved as soon as it ends (results/.../b3/<outcome>_<kind>.npz) and skipped on a rerun; before each fit the run stops
cleanly if /home/jan/work/coord/pause-drought exists. The tables are rebuilt from the saved fits after every fit.

Usage: ``pixi run python -I experiments/drought_output/b3_model.py [smoke]``
Output: results/2026-12-09-drought-output/b3_rules.csv, b3_slopes.csv, b3_morocco.csv
"""

import gc
import importlib.util
import logging
import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl
import pymc as pm

from scipy.special import logsumexp
from scipy.stats import t as student

_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("output_model", _here / "model.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)  # type: ignore[union-attr]

PROCESSED = m.PROCESSED
RESULTS = m.RESULTS
STORE = RESULTS / "b3"
PAUSE = Path("/home/jan/work/coord/pause-drought")
OUTCOMES = ["y_cer_trail", "y_cer_growth", "y_o1_trail", "y_o4_trail"]
MOROCCO_OUTCOMES = ["y_cer_trail", "y_o1_trail", "y_o4_trail"]
FIT_YEARS = (1986, 2023)
FREEZE = 2010
TERMS = ["s", "d"]
NEXT = ["s_next", "d_next"]
SAMPLE = dict(m.SAMPLE)
DRAWS = 1000
_log = logging.getLogger("b3")


def rows(panel: pl.DataFrame, outcome: str) -> pl.DataFrame:
    """Complete rows for this outcome; the same rows serve the model, its placebo and its baseline."""
    return panel.filter(pl.col("year").is_between(*FIT_YEARS)).drop_nulls([outcome, *TERMS, *NEXT]).sort("ISO", "year")


def build(df: pl.DataFrame, outcome: str, columns: list[str] | None) -> pm.Model:
    iso, idx = np.unique(df["ISO"].to_numpy(), return_inverse=True)
    years, yidx = np.unique(df["year"].to_numpy(), return_inverse=True)
    first = df.group_by("ISO").first().sort("ISO")
    g = np.array([m.INCOME.index(x) for x in first["income_group"]])
    cov = np.column_stack([first["arid_z"].to_numpy(), first["irr_z"].to_numpy()])
    nc = len(iso)
    with pm.Model() as model:
        a_sd = pm.HalfNormal("a_sd", 0.05)
        a = pm.Normal("a", 0, a_sd, shape=nc)
        tau = pm.HalfNormal("tau", 0.05)
        year = pm.Deterministic("year", tau * pm.Normal("year_z", 0, 1, shape=len(years)))
        s_m = pm.Normal("s_m", np.log(0.1), 0.7)
        s_sd = pm.HalfNormal("s_sd", 0.5)
        sigma = pm.Deterministic("sigma", pm.math.exp(s_m + s_sd * pm.Normal("s_z", 0, 1, shape=nc)))
        mu = a[idx] + year[yidx]
        if columns:
            k = len(columns)
            b_mu = pm.Normal("b_mu", 0, 0.1, shape=k)
            beta = pm.Normal("beta_cov", 0, 0.05, shape=(2, k))
            sd_g = pm.HalfNormal("sd_income", 0.05, shape=k)
            sd_c = pm.HalfNormal("sd_country", 0.05, shape=k)
            z_g = pm.Normal("z_income", 0, 1, shape=(len(m.INCOME), k))
            z_c = pm.Normal("z_country", 0, 1, shape=(nc, k))
            b = pm.Deterministic("b", b_mu + pm.math.dot(cov, beta) + sd_g * z_g[g] + sd_c * z_c)
            pm.Deterministic("avg", b.mean(axis=0))
            h = np.column_stack([df[c].to_numpy() for c in columns])
            mu = mu + (b[idx] * h).sum(axis=1)
        pm.StudentT("y", nu=m.NU, mu=mu, sigma=sigma[idx], observed=df[outcome].to_numpy())
    return model


def run_fit(df: pl.DataFrame, outcome: str, columns: list[str] | None, loglik: bool) -> dict:
    with build(df, outcome, columns) as model:
        idata = pm.sample(**SAMPLE)
        if loglik:
            pm.compute_log_likelihood(idata, model=model, progressbar=False)
    keep = np.linspace(0, SAMPLE["chains"] * SAMPLE["draws"] - 1, DRAWS).astype(int)
    out = {name: m.draws(idata, name)[keep] for name in ("a", "sigma", "tau")}
    out["iso"] = np.unique(df["ISO"].to_numpy()).astype(str)
    out["divergences"] = np.array(int(idata.sample_stats["diverging"].sum()))
    if columns:
        out.update({name: m.draws(idata, name)[keep] for name in ("b", "avg", "b_mu", "beta_cov")})
        x = az.summary(idata, var_names=["b_mu", "beta_cov", "sd_income", "sd_country", "avg"])
        out["rhat"] = np.array(float(x["r_hat"].max()))
    if loglik:
        arr = idata.log_likelihood["y"].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
        out["loglik"] = arr.astype("float32")
        out["row_year"] = df["year"].to_numpy()
    return out


def predictive(fit: dict, test: pl.DataFrame, columns: list[str] | None) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    seen = list(fit["iso"])
    test = test.filter(pl.col("ISO").is_in(seen)).sort("ISO", "year")
    idx = np.array([seen.index(x) for x in test["ISO"]])
    mu = fit["a"][:, idx]
    if columns:
        h = np.column_stack([test[c].to_numpy() for c in columns])
        mu = mu + (fit["b"][:, idx, :] * h[None]).sum(axis=2)
    scale = np.sqrt(fit["sigma"][:, idx] ** 2 + fit["tau"][:, None] ** 2)
    return mu, scale, test


def log_score(fit: dict, test: pl.DataFrame, outcome: str, columns: list[str] | None) -> float:
    mu, scale, test = predictive(fit, test, columns)
    ll = student.logpdf(test[outcome].to_numpy()[None, :], m.NU, loc=mu, scale=scale)
    return float((logsumexp(ll, axis=0) - np.log(ll.shape[0])).sum())


def loo_gain(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ll = []
    for arr in (a, b):
        d = az.from_dict({"posterior": {"x": np.zeros((1, arr.shape[0]))}, "log_likelihood": {"y": arr[None]}})
        ll.append(az.loo(d, pointwise=True))
    diff = np.asarray(ll[0].elpd_i) - np.asarray(ll[1].elpd_i)
    return float(diff.sum()), float(np.sqrt(len(diff) * diff.var()))


def jobs() -> list[tuple[str, str]]:
    out = [(o, k) for o in OUTCOMES for k in ("base", "main", "placebo", "train_base", "train_main")]
    return out + [(o, "morocco") for o in MOROCCO_OUTCOMES]


def do_job(panel: pl.DataFrame, outcome: str, kind: str) -> dict:
    d = rows(panel, outcome)
    if kind == "base":
        return run_fit(d, outcome, None, True)
    if kind == "main":
        return run_fit(d, outcome, TERMS, True)
    if kind == "placebo":
        return run_fit(d, outcome, NEXT, False)
    if kind in ("train_base", "train_main"):
        return run_fit(d.filter(pl.col("year") <= FREEZE), outcome, TERMS if kind == "train_main" else None, False)
    return run_fit(d.filter(~((pl.col("ISO") == "MAR") & (pl.col("year") >= 2019))), outcome, TERMS, False)


def load(outcome: str, kind: str) -> dict | None:
    path = STORE / f"{outcome}_{kind}.npz"
    return dict(np.load(path)) if path.exists() else None


def interval_row(x: np.ndarray) -> dict:
    lo, hi = m.interval(x)
    return {"mean": float(x.mean()), "lo": lo, "hi": hi, "p_positive": float((x > 0).mean())}


def tables(panel: pl.DataFrame) -> None:
    rules, slopes, morocco = [], [], []
    for outcome in OUTCOMES:
        d = rows(panel, outcome)
        main, placebo = load(outcome, "main"), load(outcome, "placebo")
        if main is not None:
            for k, term in enumerate(TERMS):
                for label, x in (
                    ("avg", main["avg"][:, k]),
                    ("b_mu", main["b_mu"][:, k]),
                    ("aridity_slope", main["beta_cov"][:, 0, k]),
                    ("irrigation_slope", main["beta_cov"][:, 1, k]),
                ):
                    slopes.append({"outcome": outcome, "term": term, "group": label, **interval_row(x)})
                first = d.group_by("ISO").first().sort("ISO")
                for label in m.INCOME:
                    sel = (first["income_group"] == label).to_numpy()
                    slopes.append(
                        {
                            "outcome": outcome,
                            "term": term,
                            "group": f"income:{label}",
                            **interval_row(main["b"][:, sel, k].mean(axis=1)),
                        }
                    )
                for c, code in enumerate(main["iso"]):
                    slopes.append(
                        {
                            "outcome": outcome,
                            "term": term,
                            "group": f"country:{code}",
                            **interval_row(main["b"][:, c, k]),
                        }
                    )
        base, tm, tb = load(outcome, "base"), load(outcome, "train_main"), load(outcome, "train_base")
        if all(x is not None for x in (main, placebo, base, tm, tb)):
            gain, se = loo_gain(main["loglik"], base["loglik"])
            test = d.filter(pl.col("year") > FREEZE)
            score, score_base = log_score(tm, test, outcome, TERMS), log_score(tb, test, outcome, None)
            h, p, s = (
                interval_row(main["avg"][:, 1]),
                interval_row(placebo["avg"][:, 1]),
                interval_row(main["avg"][:, 0]),
            )
            row = {
                "outcome": outcome,
                "n_obs": d.height,
                "n_countries": d["ISO"].n_unique(),
                "hinge": h["mean"],
                "hinge_lo": h["lo"],
                "hinge_hi": h["hi"],
                "linear": s["mean"],
                "linear_lo": s["lo"],
                "linear_hi": s["hi"],
                "placebo_hinge": p["mean"],
                "placebo_lo": p["lo"],
                "placebo_hi": p["hi"],
                "loo_gain": gain,
                "loo_se": se,
                "forecast_score": score,
                "forecast_base": score_base,
                "rule1": h["hi"] < 0,
                "rule2": p["lo"] <= 0 <= p["hi"],
                "rule3": gain >= 2 * se,
                "rule4": score > score_base,
                "divergences": int(main["divergences"] + placebo["divergences"] + tm["divergences"]),
                "max_rhat_slope": float(max(main["rhat"], placebo["rhat"], tm["rhat"])),
            }
            row["passes"] = row["rule1"] and row["rule2"] and row["rule3"] and row["rule4"]
            row["trustworthy"] = row["max_rhat_slope"] <= 1.01
            rules.append(row)
        mar = load(outcome, "morocco")
        if mar is not None:
            test = panel.filter(pl.col("ISO") == "MAR", pl.col("year") >= 2019).drop_nulls([outcome, *TERMS])
            mu, scale, test = predictive(mar, test, TERMS)
            rng = np.random.default_rng(1)
            sim = mu + scale * student.rvs(m.NU, size=mu.shape, random_state=rng)
            k = list(mar["iso"]).index("MAR")
            for j, r in enumerate(test.iter_rows(named=True)):
                lo, hi = m.interval(sim[:, j])
                effect = mar["b"][:, k, 0] * r["s"] + mar["b"][:, k, 1] * r["d"]
                morocco.append(
                    {
                        "outcome": outcome,
                        "year": r["year"],
                        "recorded": r[outcome],
                        "predicted": float(mu[:, j].mean()),
                        "pred_lo": lo,
                        "pred_hi": hi,
                        "inside_89": lo <= r[outcome] <= hi,
                        "drought_effect": float(effect.mean()),
                    }
                )
    for name, table in (("b3_rules.csv", rules), ("b3_slopes.csv", slopes), ("b3_morocco.csv", morocco)):
        if table:
            pl.DataFrame(table).write_csv(RESULTS / name)


def main() -> None:
    global STORE, RESULTS, DRAWS
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    panel = pl.read_parquet(PROCESSED / "b3_panel.parquet")
    wanted = jobs()
    if sys.argv[1:] == ["smoke"]:
        RESULTS = RESULTS / "b3_smoke"
        STORE = RESULTS / "fits"
        SAMPLE.update(chains=2, draws=100, tune=150)
        DRAWS = 100
        wanted = [j for j in wanted if j[0] == "y_cer_trail"]
    STORE.mkdir(parents=True, exist_ok=True)
    for outcome, kind in wanted:
        if (STORE / f"{outcome}_{kind}.npz").exists():
            continue
        if PAUSE.exists():
            _log.info("pause file present: stopping before %s %s", outcome, kind)
            break
        result = do_job(panel, outcome, kind)
        tmp = STORE / f".{outcome}_{kind}.tmp.npz"
        np.savez(tmp, **result)
        tmp.rename(STORE / f"{outcome}_{kind}.npz")
        _log.info(
            "done %s %s: divergences %d, slope r-hat %.3f",
            outcome,
            kind,
            int(result["divergences"]),
            float(result.get("rhat", np.nan)),
        )
        del result
        gc.collect()
        tables(panel)
    tables(panel)


if __name__ == "__main__":
    main()
