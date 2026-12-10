"""
Task 9 Dec, sections 5 and 6: Morocco out-of-sample test and the CatDSGE input (lost agricultural output as % of GDP per year).

Run for every hazard set of ``model.py`` and the outcomes O1, O4, O5 (no set passed the section 4 rules, so none is picked here;
all are reported and the choice is left to Jan).

Section 5 (``morocco``): refit without Morocco 2019-2024 (Morocco's trend and deviations use 1981-2018 only, so no test year enters
the training data, not even through the trend line), then predict Morocco 2019-2024: t predictive distribution with the year effect
integrated out, 89% interval. Pass rule as written: the recorded O4 and O1 deviations of 2022 lie inside the 89% interval. Also
reported: the sign and size of the predicted run of low years against the recorded one.
Section 6 (``loss``): refit on all countries 1981-2023, then for the seven case countries (MAR ZMB IND BFA LAO NPL CRI)
    loss % of GDP in a year = share of agriculture in GDP x max(0, 1 - exp(a + b h))      (also unfloored)
with a, b from the posterior (parameter uncertainty kept). Per set: empirical 1981-2024 levels from the observed hazards (posterior
mean), simulated return levels 2-100 years (1,000 posterior draws x 1,000 simulated years, hazards simulated as standard normal;
spei6+24 and spei6+36 as a bivariate normal with the country's own correlation, spei6+lags exactly with lags as shifts of the same
series), worst 3-year and 5-year cumulative loss in a simulated path. Share of agriculture: O4 value added over GDP, mean 2015-2024
(for O1: FAOSTAT agricultural value over GDP). Herd (O5): livestock units lost = mean units 2015-2023 x (1 - exp(deviation)), price per
unit = FAOSTAT livestock gross production value / livestock units, mean 2014-2023, as % of GDP; an asset loss, kept separate.
Morocco 2016: predicted O4 deviation and loss against the 2021 report (-3% GDP, -30% agricultural GDP).

Usage: ``pixi run python -I experiments/drought_output/predict.py morocco|loss`` (heavy, one fit at a time)
Output: results/2026-12-09-drought-output/morocco_test.csv, loss_country_year.csv, return_levels.csv, morocco_2016.csv
"""

import gc
import importlib.util
import logging
import sys

from pathlib import Path

import numpy as np
import polars as pl

from scipy.stats import t as student

_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("output_model", _here / "model.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)  # type: ignore[union-attr]
_spec2 = importlib.util.spec_from_file_location("output_outcomes", _here / "outcomes.py")
oc = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(oc)  # type: ignore[union-attr]

PROCESSED, RESULTS = m.PROCESSED, m.RESULTS
CASES = oc.CASES
LAST_TRAIN_MOROCCO = 2018
RETURNS = (2, 5, 10, 25, 50, 100)
DRAWS, YEARS = 1000, 1000
_log = logging.getLogger("predict")


def morocco_trend(table: pl.DataFrame) -> pl.DataFrame:
    """Morocco's deviations from the trend fitted on 1981-2018 only (all outcomes), as columns o?_full for 1981-2024."""
    mar = table.filter(pl.col("ISO") == "MAR", pl.col("year") >= 1981).sort("year")
    out = {"ISO": "MAR", "year": mar["year"].to_numpy()}
    for name, col in oc.OUTCOMES.items():
        y = mar[col].to_numpy()
        ok = np.isfinite(y) & (y > 0)
        train = ok & (mar["year"].to_numpy() <= LAST_TRAIN_MOROCCO)
        a, b = oc.line(mar["year"].to_numpy()[train].astype(float), np.log(y[train]))
        out[f"{name}_full"] = np.where(ok, np.log(np.where(ok, y, 1.0)) - (a + b * mar["year"].to_numpy()), np.nan)
    return pl.DataFrame(out, nan_to_null=True)


def draw_thin(idata, name: str, idx: np.ndarray | None = None) -> np.ndarray:
    x = m.draws(idata, name)
    keep = np.linspace(0, x.shape[0] - 1, DRAWS).astype(int)
    x = x[keep]
    return x if idx is None else x[:, idx]


def morocco() -> None:
    table = pl.read_parquet(PROCESSED / "country_year.parquet")
    hazards = pl.read_parquet(PROCESSED / "hazards.parquet").drop("aridity", "aridity_tercile")
    mar = morocco_trend(table)
    base = m.panel()
    rows = []
    for outcome in m.MAIN:
        col = f"{outcome}_full"
        train = pl.concat(
            [
                base.filter(pl.col("ISO") != "MAR"),
                base.filter(pl.col("ISO") == "MAR", pl.col("year") <= LAST_TRAIN_MOROCCO)
                .drop(col)
                .join(mar.select("year", col), on="year", how="left"),
            ],
            how="diagonal_relaxed",
        )
        test = (
            mar.select("year", col)
            .join(hazards.filter(pl.col("ISO") == "MAR"), on="year")
            .filter(pl.col("year") > LAST_TRAIN_MOROCCO)
        )
        for hazard_set in m.SETS:
            d = m.rows_for(train, outcome, "full", hazard_set)
            idata = m.fit(d, outcome, "full", m.terms(hazard_set, False))
            seen = list(idata.attrs["countries"])
            k = seen.index("MAR")
            a = draw_thin(idata, "a")[:, k]
            b = draw_thin(idata, "b")[:, k, :]
            scale = np.sqrt(draw_thin(idata, "sigma")[:, k] ** 2 + draw_thin(idata, "tau") ** 2)
            rng = np.random.default_rng(1)
            for r in test.drop_nulls([col, *m.terms(hazard_set, False)]).iter_rows(named=True):
                h = np.array([r[c] for c in m.terms(hazard_set, False)])
                mu = a + b @ h
                sim = mu + scale * student.rvs(m.NU, size=mu.shape, random_state=rng)
                lo, hi = m.interval(sim)
                rows.append(
                    {
                        "outcome": outcome,
                        "set": hazard_set,
                        "year": r["year"],
                        "recorded": r[col],
                        "predicted_mean": float(mu.mean()),
                        "pred_lo": lo,
                        "pred_hi": hi,
                        "inside_89": lo <= r[col] <= hi,
                        "recorded_ln_to_pct": 100 * (np.exp(r[col]) - 1),
                        "divergences": idata.attrs["divergences"],
                        "max_rhat_slope": idata.attrs["rhat_slope"],
                    }
                )
            del idata
            gc.collect()
            _log.info("morocco test %s %s done", outcome, hazard_set)
            pl.DataFrame(rows).write_csv(RESULTS / "morocco_test.csv")


def share_and_prices(table: pl.DataFrame) -> pl.DataFrame:
    t = table.filter(pl.col("ISO").is_in(CASES))
    recent = t.filter(pl.col("year").is_between(2015, 2024))
    earlier = t.filter(pl.col("year").is_between(2014, 2023))
    return (
        recent.group_by("ISO")
        .agg(
            (pl.col("agri_va_usd2025") / pl.col("gdp_usd2025")).mean().alias("share_o4"),
            (pl.col("fao_agriculture_usd2025") / pl.col("gdp_usd2025")).mean().alias("share_o1"),
            pl.col("gdp_usd2025").mean().alias("gdp"),
        )
        .join(
            earlier.group_by("ISO").agg(
                (pl.col("fao_livestock_usd2025") / pl.col("livestock_units")).mean().alias("price_per_lu"),
                pl.col("livestock_units").mean().alias("lu_level"),
            ),
            on="ISO",
        )
    )


def simulate_hazards(set_terms: list[str], rho: float, rng: np.random.Generator) -> np.ndarray:
    """(DRAWS, YEARS, terms) standard-normal hazard years for a set."""
    n = len(set_terms)
    if n == 1:
        return rng.standard_normal((DRAWS, YEARS, 1))
    if set_terms[1] in ("z_spei6_lag1",):
        s = rng.standard_normal((DRAWS, YEARS + 2))
        return np.stack([s[:, 2:], s[:, 1:-1], s[:, :-2]], axis=2)
    z1 = rng.standard_normal((DRAWS, YEARS))
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal((DRAWS, YEARS))
    return np.stack([z1, z2], axis=2)


def loss() -> None:
    table = pl.read_parquet(PROCESSED / "country_year.parquet")
    hazards = pl.read_parquet(PROCESSED / "hazards.parquet")
    info = share_and_prices(table)
    base = m.panel()
    years_rows, ret_rows, m16 = [], [], []
    rng = np.random.default_rng(7)
    for outcome in m.MAIN:
        for hazard_set in m.SETS:
            cols = m.terms(hazard_set, False)
            d = m.rows_for(base, outcome, "full", hazard_set)
            idata = m.fit(d, outcome, "full", cols)
            seen = list(idata.attrs["countries"])
            a_all, b_all = draw_thin(idata, "a"), draw_thin(idata, "b")
            for iso in CASES:
                if iso not in seen:
                    continue
                k = seen.index(iso)
                a, b = a_all[:, k], b_all[:, k, :]
                inf = info.filter(pl.col("ISO") == iso).to_dicts()[0]
                hz = hazards.filter(pl.col("ISO") == iso).drop_nulls(cols).sort("year")
                if outcome == "o5":
                    scale_value = inf["lu_level"] * inf["price_per_lu"] / inf["gdp"]
                else:
                    scale_value = inf["share_o4" if outcome == "o4" else "share_o1"]
                # empirical years (posterior mean parameters), floored and unfloored
                h_obs = hz.select(cols).to_numpy()
                mu_obs = a.mean() + h_obs @ b.mean(axis=0)
                for year, mu in zip(hz["year"].to_list(), mu_obs, strict=True):
                    years_rows.append(
                        {
                            "outcome": outcome,
                            "set": hazard_set,
                            "ISO": iso,
                            "year": year,
                            "deviation": float(mu),
                            "loss_pct_gdp": float(100 * scale_value * max(0.0, 1 - np.exp(mu))),
                            "loss_pct_gdp_unfloored": float(100 * scale_value * (1 - np.exp(mu))),
                            "loss_pct_of_sector": float(100 * max(0.0, 1 - np.exp(mu))),
                        }
                    )
                rho = float(np.corrcoef(h_obs[:, 0], h_obs[:, 1])[0, 1]) if len(cols) == 2 else 0.0
                h = simulate_hazards(cols, rho, rng)
                mu = a[:, None] + (h * b[:, None, :]).sum(axis=2)
                lossy = 100 * scale_value * np.maximum(0.0, 1 - np.exp(mu))  # (draws, years)
                row = {"outcome": outcome, "set": hazard_set, "ISO": iso, "scale_pct_gdp": 100 * scale_value}
                for T in RETURNS:
                    q = np.quantile(lossy, 1 - 1 / T, axis=1)  # per posterior draw
                    row[f"return_{T}"] = float(np.quantile(lossy, 1 - 1 / T))
                    row[f"return_{T}_lo"], row[f"return_{T}_hi"] = m.interval(q)
                emp = np.array([100 * scale_value * max(0.0, 1 - np.exp(x)) for x in mu_obs])
                row["empirical_mean"], row["empirical_max"], row["simulated_mean"] = (
                    float(emp.mean()),
                    float(emp.max()),
                    float(lossy.mean()),
                )
                for w in (3, 5):
                    cz = np.concatenate([np.zeros((DRAWS, 1)), np.cumsum(lossy, axis=1)], axis=1)
                    run = cz[:, w:] - cz[:, :-w]
                    worst = run.max(axis=1)
                    row[f"worst_{w}yr"] = float(np.median(worst))
                    row[f"worst_{w}yr_lo"], row[f"worst_{w}yr_hi"] = m.interval(worst)
                ret_rows.append(row)
                if iso == "MAR":
                    mu16 = float(
                        a.mean() + hz.filter(pl.col("year") == 2016).select(cols).to_numpy()[0] @ b.mean(axis=0)
                    )
                    m16.append(
                        {
                            "outcome": outcome,
                            "set": hazard_set,
                            "deviation_2016": mu16,
                            "pct_of_sector": 100 * (1 - np.exp(mu16)),
                            "pct_gdp": 100 * scale_value * (1 - np.exp(mu16)),
                            "report_pct_gdp": 3.0,
                            "report_pct_agri": 30.0,
                        }
                    )
            del idata
            gc.collect()
            _log.info("loss %s %s done", outcome, hazard_set)
            for name, rows in (
                ("loss_country_year.csv", years_rows),
                ("return_levels.csv", ret_rows),
                ("morocco_2016.csv", m16),
            ):
                pl.DataFrame(rows).write_csv(RESULTS / name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    (morocco if sys.argv[1:] == ["morocco"] else loss)()
