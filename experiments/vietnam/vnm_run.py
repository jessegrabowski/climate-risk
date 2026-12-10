"""
Task 7 Dec b, step 2: Viet Nam's loss curves, yearly count and record check in the current setup (main spec v2).

Years 2000, 2010 and 2018 (past), 2023 (today), 2030, 2045 and 2055 (future, SSP1, 2, 3 and 5). Past years: the observed
population and GDP per capita of that year (World Bank, as in the panel) and the observed 1981-2023 weather moved by the
CMIP6 change from the 20-year window centred on 2023 to the one centred on that year (``past_case.py``). Future years: SSP
paths and the same delta method (``curves.py``). The recording effect is held at 2023 throughout.

Writes ``results/2026-12-07-vietnam/vietnam-curves.csv`` (levels, EAL, counts), ``record-check.csv`` and ``counts-fitted.csv``.
Usage: ``pixi run python experiments/vietnam/vnm_run.py``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
for sub in ("fiscal", "recovery", "prior_predictive", "scenarios", "main_spec", "record_check"):
    sys.path.insert(0, str(HERE.parent / sub))
sys.path.insert(0, str(HERE))

import curves
import levels
import past_case
import run_level

from curves import economy, scenarios, ssp_paths

OUT = Path("results/2026-12-07-vietnam")
ISO = "VNM"
COUNTS_FIT = Path("data/idata/spec-v2/frequency_linear_all.nc")
SIZE = Path("data/idata/spec-v2/size_skewed_by_size_all.nc")
CHANCE = Path("data/idata/main_spec/all_occurrence_b.nc")
PAST, FUTURE = (2000, 2010, 2018), (2030, 2045, 2055)
SSPS = (1, 2, 3, 5)

_growth = ssp_paths.growth


def observed_growth(table, iso, scenario, quantity, year):
    """Past years: population and GDP per capita of that year over 2023 from the panel (observed)."""
    if year >= 2024:
        return _growth(table, iso, scenario, quantity, year)
    mine = PANEL.filter(pl.col("ISO") == iso)
    then, now = mine.filter(pl.col("year") == year), mine.filter(pl.col("year") == scenarios.NOW)
    column = {"population": "ln_population", "gdp_per_capita": "ln_gdp_pc"}[quantity]
    return float(np.exp(then[column][0] - now[column][0]))


ssp_paths.growth = observed_growth
PANEL = scenarios.build_panel()


class VnmCurves(curves.Curves):
    def climate(self, year: int, ssp: int):
        if year >= 2024:
            return super().climate(year, ssp)
        case = past_case.case(year, ssp)
        rng = np.random.default_rng(1)
        models = scenarios.usable_models(case["rain"], self.pool, ["dz", "rel_change_mean"])
        picked = [models[i] for i in rng.integers(0, len(models), scenarios.DRAWS)]
        ratios = {k: self.storms.ratios(case["storm_warming"], n) for k, n in (("median", 2), ("p05", 0), ("p95", 4))}
        case["rain_models"] = len(models)
        return case, picked, ratios

    def columns(self, year: int | None, ssp: int | None) -> dict[str, np.ndarray]:
        """The country's covariates for a year: observed weather moved to it, population and income moved."""
        _, columns, _ = self.observed(ISO)
        if year is None or year == scenarios.NOW:
            return columns
        case, picked, ratios = self.climate(year, ssp)
        warm = scenarios.shift_weather(case, ISO, columns, picked, ratios, "central", 0.0)[0]
        return economy.moved(
            warm,
            ssp_paths.growth(self.paths, ISO, f"SSP{ssp}", "population", year),
            ssp_paths.growth(self.paths, ISO, f"SSP{ssp}", "gdp_per_capita", year),
        )


class Counts:
    """Spec v2 counts model (zero-inflated negative binomial, softplus) for Viet Nam's rows."""

    def __init__(self) -> None:
        panel = levels.d.unpriced.flags(levels.d.build_panel())
        prepared = levels.d._prepare(panel, levels.d.LINEAR, [levels.d.COUNTS])
        raw = pl.from_pandas(prepared[levels.d.LINEAR].reset_index(drop=True))
        self.raw = raw
        self.fit = scenarios.Linear(COUNTS_FIT, raw, levels.d.LINEAR, ("psi", "alpha"))
        standardized = prepared[[f"{f}__standardized" for f in levels.d.LINEAR]].to_numpy()
        assert np.allclose((raw.to_numpy() - self.fit.mean) / self.fit.sd, standardized), "standardisation differs"
        self.prepared = prepared

    def draw(self, columns: dict[str, np.ndarray], rng: np.random.Generator, fit=None) -> tuple[np.ndarray, np.ndarray]:
        """Per draw: mean yearly count over the weather years, and one simulated count per draw and year."""
        fit = fit or self.fit
        eta = fit(ISO, {f: columns[f] for f in levels.d.LINEAR})
        mu = np.clip(np.logaddexp(0.0, eta), scenarios.MIN_RATE, scenarios.MAX_MU)
        psi, alpha = fit.extra["psi"][:, None], fit.extra["alpha"][:, None]
        mean = (psi * mu).mean(axis=1)
        nb = rng.negative_binomial(alpha, alpha / (alpha + mu))
        simulated = np.where(rng.random(mu.shape) < psi, nb, 0)
        return mean, simulated


def count_rows(label: dict, mean: np.ndarray, simulated: np.ndarray) -> list[dict]:
    low, middle, high = np.quantile(mean, [0.025, 0.5, 0.975])
    pooled = np.quantile(simulated, [0.025, 0.975])
    return [
        {
            **label,
            "quantity": "count_mean",
            "headline_usd2025": float(mean.mean()),
            "perdraw_lb_usd2025": float(low),
            "perdraw_median_usd2025": float(middle),
            "perdraw_ub_usd2025": float(high),
        },
        {
            **label,
            "quantity": "count_predictive_p97_5",
            "headline_usd2025": float(pooled[1]),
            "perdraw_lb_usd2025": float(pooled[0]),
            "perdraw_median_usd2025": float(np.median(simulated)),
            "perdraw_ub_usd2025": float(pooled[1]),
        },
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    past_case.check()
    c = VnmCurves([ISO], spec="v2")
    counts = Counts()
    rng = np.random.default_rng(20261207)
    rows: list[dict] = []
    cases = [(None, None)] + [(y, 2) for y in PAST] + [(y, s) for y in FUTURE for s in SSPS]
    for year, ssp in cases:
        result, info = c.curve(ISO, [ISO], year, ssp)
        mean, simulated = counts.draw(c.columns(year, ssp), rng)
        label = {
            k: result[0][k] for k in ("area", "case", "year", "ssp", "gdp_usd2025", "spec", "recording", "baseline")
        }
        label["window"] = info.get("window", "observed 1981-2023")
        label["storm_warming"] = info.get("storm_warming", 0.0)
        for r in result:
            rows.append(r | {"window": label["window"], "storm_warming": label["storm_warming"]})
        rows += [r | {"headline_pct_gdp": None} for r in count_rows(label, mean, simulated)]
        print(
            year,
            ssp,
            {
                r["quantity"]: round(r["headline_usd2025"] / 1e6, 1)
                for r in result
                if r["quantity"] in ("once_in_4", "once_in_10", "once_in_50", "once_in_100", "expected")
            },
            "count %.2f" % mean.mean(),
            flush=True,
        )
    pl.DataFrame(rows, infer_schema_length=None).write_csv(OUT / "vietnam-curves.csv", float_precision=4)

    # Fitted counts with each year's own year effect, observed covariates (late 1980s and the recent decade).
    fitted = []
    mine = counts.prepared.reset_index(drop=True)
    years_all = levels.d.counts_design()[0]
    iso_rows = np.flatnonzero(np.asarray(levels.d.counts_design()[0].isos)[levels.d.counts_design()[0].iso_idx] == ISO)
    year_of = levels.d.counts_design()[0].years[levels.d.counts_design()[0].year_idx[iso_rows]]
    for label, (a, b) in {"1985-89": (1985, 1989), "1990-99": (1990, 1999), "2014-23": (2014, 2023)}.items():
        means, sims = [], []
        for y in range(a, b + 1):
            if y not in year_of:
                continue
            position = iso_rows[list(year_of).index(y)]
            fit = scenarios.Linear(COUNTS_FIT, counts.raw, levels.d.LINEAR, ("psi", "alpha"), year=y)
            cols = {f: counts.raw[f].to_numpy()[[position]] for f in levels.d.LINEAR}
            m, s = counts.draw(cols, rng, fit)
            means.append(m)
            sims.append(s[:, 0])
        m, s = np.mean(means, axis=0), np.concatenate(sims)
        recorded = float(
            np.mean(
                [levels.d.counts_design()[1][iso_rows[list(year_of).index(y)]] for y in range(a, b + 1) if y in year_of]
            )
        )
        low, high = np.quantile(m, [0.025, 0.975])
        fitted.append(
            {
                "window": label,
                "fitted_mean": float(m.mean()),
                "lb95": float(low),
                "ub95": float(high),
                "predictive_p97_5": float(np.quantile(s, 0.975)),
                "recorded_mean": recorded,
                "years": len(means),
            }
        )
        print(fitted[-1], flush=True)
    pl.DataFrame(fitted).write_csv(OUT / "counts-fitted.csv", float_precision=4)

    # Record check, as in task 7 Dec a, step 2.
    import importlib.util

    spec = importlib.util.spec_from_file_location("record_run", HERE.parent / "record_check" / "run.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    design, recorded, _ = levels.d.damage_design()
    size = levels.draws_from(run_level.posterior_of(SIZE), design, levels.SIZE_SCALARS, rc.HISTORIES)
    chance = levels.draws_from(run_level.posterior_of(CHANCE), design, (), rc.HISTORIES)
    year, iso = design.rows["year"].to_numpy(), design.rows["ISO"].to_numpy()
    rng = np.random.default_rng(rc.SEED + 1)
    out = []
    for area, members in (("VNM", [ISO]), ("sea", scenarios.SEA)):
        row = {"area": area}
        for window, (first, last) in rc.WINDOWS.items():
            sel = np.flatnonzero(np.isin(iso, members) & (year >= first) & (year <= last))
            total = rc.simulate_totals(levels.damage_parts(size, chance, design, sel, held=False), rng) / 1000
            actual = recorded[sel].sum() / 1000
            low, middle, high = np.quantile(total, [0.05, 0.5, 0.95])
            years = last - first + 1
            row |= {
                f"rows_{window}": len(sel),
                f"recorded_total_{window}": actual,
                f"sim_p05_{window}": low,
                f"sim_median_{window}": middle,
                f"sim_p95_{window}": high,
                f"percentile_{window}": rc.percentile(total, actual),
                f"pass_{window}": bool(low <= actual <= high),
                f"eal_per_year_{window}": total.mean() / years,
                f"median_mean_per_year_{window}": middle / years,
                f"recorded_per_year_{window}": actual / years,
                f"eal_over_record_{window}": total.mean() / actual,
                f"median_over_record_{window}": middle / actual,
            }
        out.append(row)
        print(row, flush=True)
    pl.DataFrame(out).write_csv(OUT / "record-check.csv", float_precision=4)


if __name__ == "__main__":
    main()
