"""
Steps 2 and 3 of task 1 Dec b: the income term of the count model, and the damage candidates against the three rules.

Step 2: keep ln GDP per capita squared only if it beats the linear form by more than 2 standard errors BOTH by PSIS-LOO
(all rows) and in the forecast test (fit 1990-2010, predict 2011-2023, year effect held; standard error by country).

Step 3, rules fixed in the task before any of these fits:
    a  recorded totals inside the 89% range of simulated totals, 1991-2000, 2001-10, 2011-23 and 1991-2023
    b  each case country's and Southeast Asia's recorded 2014-23 total inside the 89% range of simulated 10-year totals
    c  fit on 1990-2010, predict 2011-23: the share of recorded losses below each country-year's predicted 10%, 50%
       and 90% points (of the size of a loss, given one) is within 5 points of 10, 50 and 90
Among candidates passing all three, the best held-out score: the log predictive density of 2011-23 (chance of a priced
loss times the density of its size), fitted on 1990-2010.

Usage: ``pixi run python experiments/fiscal/evaluate.py [counts|damage]``
"""

import gc
import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit, logsumexp
from scipy.stats import norm, skewnorm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from spec import FREQUENCY, IDATA, build_panel, load_experiment

from climate_risk.models.frequency import TARGET as COUNTS

fits = load_experiment("fiscal", "fits", "fiscal_fits")
tail, unpriced = fits.tail, fits.unpriced
counts_test = load_experiment("hazard_frequency", "forecast", "forecast_test")
FITS, RESULTS = fits.FITS, fits.RESULTS
SEA = ["MMR", "THA", "LAO", "KHM", "VNM", "IDN", "MYS", "PHL", "TLS"]
AREAS = {c: [c] for c in ["LAO", "NPL", "ZMB", "BFA", "CRI", "MAR"]} | {"sea": SEA}
PERIODS = ((1991, 2000), (2001, 2010), (2011, 2023), (1991, 2023))
RECENT = (2014, 2023)
THIN, SIMULATIONS = 4, 10  # 2,000 posterior draws, each simulated 10 times
POINTS, TOLERANCE = (0.1, 0.5, 0.9), 0.05


def difference_row(test: str, first: np.ndarray, second: np.ndarray, iso: np.ndarray, by_country: bool) -> dict:
    difference = first - second
    plain = float(np.sqrt(difference.size * difference.var(ddof=1)))
    clustered = float(counts_test.clustered_se(difference, iso))
    return {
        "test": test,
        "square_minus_linear": float(difference.sum()),
        "se_rows": plain,
        "se_countries": clustered,
        "se_used": clustered if by_country else plain,
        "square_wins_by_over_2_se": bool(difference.sum() > 2 * (clustered if by_country else plain)),
    }


def counts() -> None:
    panel = build_panel()
    train, test, _ = unpriced.split_of.split()
    pointwise = {}
    for form, path in (("square", IDATA / "frequency_main.nc"), ("linear", FITS / "frequency_linear_all.nc")):
        with xr.open_datatree(path) as idata:
            idata.load()
            pointwise[form] = np.asarray(az.loo(idata, var_name=COUNTS, pointwise=True).elpd_i)
    rows = [difference_row("PSIS-LOO", pointwise["square"], pointwise["linear"], panel["ISO"].to_numpy(), False)]
    observed = test[COUNTS].to_numpy().astype(int)
    for form, path, features in (
        ("square", IDATA / "forecast_main.nc", FREQUENCY),
        ("linear", FITS / "frequency_linear_train.nc", fits.LINEAR),
    ):
        with xr.open_datatree(path) as idata:
            idata.load()
            draws = counts_test.held_out_draws(idata, train, test, features, np.random.default_rng(1))["held"]
        pointwise[form] = counts_test.log_density(observed, *draws)
    iso = test["ISO"].to_numpy()
    rows.append(difference_row("forecast 2011-2023", pointwise["square"], pointwise["linear"], iso, True))
    table = pl.DataFrame(rows)
    table.write_csv(RESULTS / "step2_income_term.csv", float_precision=3)
    keep = bool(table["square_wins_by_over_2_se"].all())
    print(table, f"keep the square: {keep}", sep="\n")


def distribution(size_path: Path, chance_path: Path, rows: pl.DataFrame, scaling: pl.DataFrame):
    """Draws x rows: parts of ln(loss) given a loss, and the chance of a priced loss."""
    with xr.open_datatree(size_path) as idata:
        idata.load()
        parts = tail.parts(idata, rows, scaling, THIN)
    gc.collect()
    with xr.open_datatree(chance_path) as idata:
        idata.load()
        chance = expit(unpriced.linear(idata, rows, scaling)[::THIN])
    gc.collect()
    return parts, chance


def total_row(candidate: str, rule: str, area: str, years: tuple[int, int], parts, chance, rows) -> dict:
    mine = rows["year"].is_between(*years).to_numpy()
    if area != "all":
        mine &= np.isin(rows["ISO"].to_numpy(), AREAS[area])
    subset = {k: (v[:, mine] if v.shape[1] > 1 else v) for k, v in parts.items()}
    rng = np.random.default_rng(1)
    simulated = np.concatenate([tail.totals(subset, chance[:, mine], rng)[1] for _ in range(SIMULATIONS)])
    low, high = np.quantile(simulated, [0.055, 0.945])
    recorded = float(rows[tail.TARGET].fill_null(0).to_numpy()[mine].sum()) / 1e6
    return {
        "candidate": candidate,
        "rule": rule,
        "area": area,
        "years": f"{years[0]}-{years[1]}",
        "recorded_busd": recorded,
        "simulated_median": float(np.median(simulated)),
        "lb": float(low),
        "ub": float(high),
        "pass": bool(low <= recorded <= high),
    }


def damage() -> None:
    panel = unpriced.flags(build_panel())
    recent = panel.filter(pl.col("year") >= fits.FIRST_RECENT)
    train, test, _ = unpriced.split_of.split()
    train, test = unpriced.flags(train), unpriced.flags(test)
    candidates = {
        "i": {
            "rows": panel,
            "all": (IDATA / "size_skewed_by_size_all.nc", IDATA / "all_occurrence_b.nc"),
            "train": (IDATA / "size_skewed_by_size_train.nc", IDATA / "forecast_occurrence_b.nc"),
        },
        "ii": {
            "rows": recent,
            "all": (FITS / "size_ii_all.nc", FITS / "occurrence_b_1990.nc"),
            "train": (IDATA / "size_skewed_by_size_train.nc", IDATA / "forecast_occurrence_b.nc"),
        },
        "iii": {
            "rows": recent,
            "all": (FITS / "size_iii_all.nc", FITS / "occurrence_b_1990.nc"),
            "train": (FITS / "size_iii_train.nc", IDATA / "forecast_occurrence_b.nc"),
        },
    }
    happened = test["priced"].to_numpy()
    ln_loss = np.log(np.where(happened, test[tail.TARGET].fill_null(0).to_numpy(), 1.0))
    totals, calibration, scores, pointwise = [], [], [], {}
    for name, setting in candidates.items():
        rows = setting["rows"]
        parts, chance = distribution(*setting["all"], rows, rows)
        totals += [total_row(name, "a", "all", years, parts, chance, rows) for years in PERIODS]
        totals += [total_row(name, "b", area, RECENT, parts, chance, rows) for area in AREAS]
        parts, chance = distribution(*setting["train"], test, train)
        z = (ln_loss - parts["mu"]) / parts["spread"]
        alpha = np.broadcast_to(parts["alpha"], z.shape)
        place = np.zeros(int(happened.sum()))
        for first in range(0, len(z), 100):
            block = slice(first, first + 100)
            place += skewnorm.cdf(z[block][:, happened], alpha[block][:, happened]).sum(axis=0)
        place /= len(z)
        for point in POINTS:
            share = float((place < point).mean())
            calibration.append(
                {
                    "candidate": name,
                    "point": point,
                    "share_below": share,
                    "losses": len(place),
                    "pass": abs(share - point) <= TOLERANCE + 1e-9,
                }
            )
        size = np.log(2) + norm.logpdf(z) + norm.logcdf(alpha * z) - np.log(parts["spread"])
        each = np.where(happened, np.log(chance) + size, np.log1p(-chance))
        pointwise[name] = logsumexp(each, axis=0) - np.log(len(each))
        scores.append({"candidate": name, "held_out_log_score_2011_23": float(pointwise[name].sum())})
        print(f"== candidate {name} done", flush=True)
        del parts, chance, z, size, each
        gc.collect()
    totals, calibration = pl.DataFrame(totals), pl.DataFrame(calibration)
    totals.write_csv(RESULTS / "step3_totals.csv", float_precision=4)
    calibration.write_csv(RESULTS / "step3_calibration.csv", float_precision=4)
    for row in scores:
        name = row["candidate"]
        for rule, table in (("a", totals), ("b", totals), ("c", calibration)):
            mine = table.filter(pl.col("candidate") == name)
            if rule != "c":
                mine = mine.filter(pl.col("rule") == rule)
            row[f"rule_{rule}"] = bool(mine["pass"].all())
        row["passes_all"] = row["rule_a"] and row["rule_b"] and row["rule_c"]
        difference = pointwise[name] - pointwise["i"]
        row["minus_i"] = float(difference.sum())
        row["se_of_difference"] = float(counts_test.clustered_se(difference, test["ISO"].to_numpy()))
    pl.DataFrame(scores).write_csv(RESULTS / "step3_verdict.csv", float_precision=3)
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(12)
    print(totals, calibration, pl.DataFrame(scores), sep="\n", flush=True)


if __name__ == "__main__":
    {"counts": counts, "damage": damage}[sys.argv[1]]()
