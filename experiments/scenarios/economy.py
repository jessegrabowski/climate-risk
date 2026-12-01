"""
Scenarios with population and income paths (task 1 Dec, part B).

Four runs per country and case, expected yearly disaster count and priced loss (loss version b, skewed size model):

    today   observed 1981-2023 weather, 2023 population, income and recording
    E       population and GDP per capita moved along the SSP path, weather as today
    H       weather moved to the case, population and income as today (the existing tables)
    B       both

E_population and E_income move one of the two. Ratios are to today; ``overlap`` is B / (E x H), per draw.
Population density moves with population (fixed land area). The recording effect stays at 2023, and the population
grid that weights the weather hazards is not moved. Drought has no economic covariates and is not repeated here.

    2 C                 SSP2 paths in the median year the CMIP6 models reach 2 C under SSP2-4.5
    4 C                 SSP5 paths in the median year under SSP5-8.5
    SSP2-4.5 2041-60    SSP2 paths in 2050
    SSP5-8.5 2081-2100  SSP5 paths in 2090

Needs the files of ``project.py --tail`` and ``ssp_paths.py``. Usage:
``pixi run python experiments/scenarios/economy.py``
"""

import math

from pathlib import Path

import numpy as np
import polars as pl
import project as scenarios
import ssp_paths

from scipy.special import expit

RESULTS = Path("results/2026-12-01-ssp-exposure")
SAVED = Path("results/2026-11-30-large-losses/scenarios/projections.csv")
COUNTRIES = ["LAO", "NPL", "ZMB", "BFA", "CRI", "MAR"]
CASES = {
    "2.0 C": {"ssp": "SSP2", "level": 2.0, "pathway": "ssp245"},
    "4.0 C": {"ssp": "SSP5", "level": 4.0, "pathway": "ssp585"},
    "ssp245 2041-2060": {"ssp": "SSP2", "year": 2050},
    "ssp585 2081-2100": {"ssp": "SSP5", "year": 2090},
}
GDP, SQUARE = "ln_gdp_pc", "square_ln_gdp_pc"
POPULATION, DENSITY = "ln_population", "ln_population_density"
END = 2100


def case_years(table: list[pl.DataFrame]) -> dict[str, int]:
    """The path year of every case; appends the per-model crossing years to ``table``."""
    years = {}
    for name, case in CASES.items():
        if "year" in case:
            years[name] = case["year"]
            continue
        crossing = ssp_paths.crossing_years(case["level"], case["pathway"])
        table.append(crossing)
        # A model that does not reach the level by 2081-2100 counts as later than any year.
        values = np.array([math.inf if y is None else y for y in crossing["year"].to_list()], dtype=float)
        median = float(np.median(values))
        years[name] = END if median > END else round(median)
        print(
            f"{name}: median year {median} from {len(values)} models, {int(np.isinf(values).sum())} not by 2090",
            flush=True,
        )
    return years


def moved(observed: dict[str, np.ndarray], population: float, income: float) -> dict[str, np.ndarray]:
    """Observed columns with population and GDP per capita multiplied by the given growth factors."""
    columns = dict(observed)
    columns[POPULATION] = observed[POPULATION] + np.log(population)
    columns[DENSITY] = observed[DENSITY] + np.log(population)
    columns[GDP] = observed[GDP] + np.log(income)
    columns[SQUARE] = columns[GDP] ** 2
    return columns


def main(count_fit: Path | None = None, out: Path | None = None) -> None:
    """
    Run the cases. With ``count_fit``, a count model without the GDP square (task 1 Dec b, step 2) replaces the main
    one and only the count ratios are written, to ``out``.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = scenarios.build_panel()
    known = set(panel["ISO"].unique())
    pool = sorted(set(scenarios.CASE_COUNTRIES) | set(scenarios.SEA) & known)
    assert np.allclose(panel[SQUARE].to_numpy(), panel[GDP].to_numpy() ** 2)
    follow = float(np.polyfit(panel[scenarios.RAIN].to_numpy(), panel[scenarios.FLOW].to_numpy(), 1)[0])
    paths = ssp_paths.read_table()
    crossing: list[pl.DataFrame] = []
    years = case_years(crossing)

    features = scenarios.FREQUENCY if count_fit is None else [f for f in scenarios.FREQUENCY if f != SQUARE]
    path = scenarios.IDATA / "frequency_main.nc" if count_fit is None else count_fit
    frequency = scenarios.Linear(path, panel, features, ("psi",))
    size = scenarios.LossSize(panel, skewed_by_size=True)
    chance = scenarios.Linear(scenarios.IDATA / "all_occurrence_b.nc", panel, scenarios.DAMAGE)
    storms = scenarios.emulator.Storms()
    climate = {c["case"]: c for c in scenarios.climate_cases()}

    def expected(iso: str, columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        rate = np.clip(np.logaddexp(0.0, frequency(iso, columns)), scenarios.MIN_RATE, scenarios.MAX_MU)
        loss = expit(chance(iso, columns)) * scenarios.tail.expected_size(size(iso, columns))
        return {"events": (frequency.extra["psi"][:, None] * rate).mean(axis=1), "loss": loss.mean(axis=1) / 1000}

    results: dict[tuple, np.ndarray] = {}  # (case, ISO, run, quantity) -> draws
    path_rows, range_rows, square_rows = [], [], []
    for name, setting in CASES.items():
        case, year = climate[name], years[name]
        # Climate models paired with posterior draws exactly as in project.py.
        rng = np.random.default_rng(1)
        models = scenarios.usable_models(case["rain"], pool, ["dz", "rel_change_mean"])
        picked = [models[i] for i in rng.integers(0, len(models), scenarios.DRAWS)]
        ratios = {
            key: storms.ratios(case["storm_warming"], index) for key, index in (("median", 2), ("p05", 0), ("p95", 4))
        }
        for iso in pool:
            mine = panel.filter(pl.col("ISO") == iso).sort("year")
            now = mine.filter(pl.col("year") == scenarios.NOW)
            observed = {f: mine[f].to_numpy() for f in {*scenarios.FREQUENCY, *scenarios.DAMAGE}}
            for control in set(scenarios.FREQUENCY + scenarios.DAMAGE) - {
                scenarios.RAIN,
                scenarios.TC,
                scenarios.TC_RAIN,
                scenarios.FLOW,
            }:
                observed[control] = np.full(mine.height, now[control][0])
            population = ssp_paths.growth(paths, iso, setting["ssp"], "population", year)
            income = ssp_paths.growth(paths, iso, setting["ssp"], "gdp_per_capita", year)
            warm = scenarios.shift_weather(case, iso, observed, picked, ratios, "central", follow)[0]
            runs = {
                "today": observed,
                "E": moved(observed, population, income),
                "E_population": moved(observed, population, 1.0),
                "E_income": moved(observed, 1.0, income),
                "H": warm,
                "B": moved(warm, population, income),
            }
            for run, columns in runs.items():
                for quantity, draws in expected(iso, columns).items():
                    results[name, iso, run, quantity] = draws
            path_rows.append(
                {
                    "case": name,
                    "ISO": iso,
                    "ssp": setting["ssp"],
                    "year": year,
                    "population_factor": population,
                    "gdp_per_capita_factor": income,
                }
            )
            if count_fit is not None:
                continue  # the checks below do not depend on the count model, or concern the square
            future = runs["E"]
            for variable in (GDP, POPULATION, DENSITY):
                value = float(future[variable][0])
                record = mine[variable]
                range_rows.append(
                    {
                        "case": name,
                        "ISO": iso,
                        "variable": variable,
                        "today": float(observed[variable][0]),
                        "path": value,
                        "above_panel": value > panel[variable].max(),
                        "below_panel": value < panel[variable].min(),
                        "above_own_record": value > record.max(),
                        "below_own_record": value < record.min(),
                    }
                )
            # The income terms of the count model's linear predictor: a quadratic in ln GDP per capita.
            linear, square = (frequency.features.index(f) for f in (GDP, SQUARE))
            b1 = frequency.beta[:, linear] / frequency.sd[linear]
            b2 = frequency.beta[:, square] / frequency.sd[square]
            then, later = float(observed[GDP][0]), float(future[GDP][0])
            turning = -b1 / (2 * b2)
            slope_then, slope_later = b1 + 2 * b2 * then, b1 + 2 * b2 * later
            change = b1 * (later - then) + b2 * (later**2 - then**2)
            square_rows.append(
                {
                    "case": name,
                    "ISO": iso,
                    "ln_gdp_today": then,
                    "ln_gdp_path": later,
                    "turning_point_median": float(np.median(turning)),
                    "share_draws_slope_changes_sign": float((np.sign(slope_then) != np.sign(slope_later)).mean()),
                    "share_draws_effect_against_todays_slope": float((np.sign(change) != np.sign(slope_then)).mean()),
                    "income_effect_on_linear_predictor": float(np.median(change)),
                    "same_at_todays_slope": float(np.median(slope_then * (later - then))),
                    # Income pushes the count the opposite way from its slope today: the square term's doing.
                    "reversed_by_square_term": bool(np.median(change) * np.median(slope_then) < 0),
                }
            )
        print(f"== {name} done (path year {year})", flush=True)

    members = {iso: [iso] for iso in COUNTRIES} | {"sea": [c for c in scenarios.SEA if c in known]}
    rows = []
    for name in CASES:
        for area, isos in members.items():
            for quantity in ("events", "loss"):
                total = {
                    run: sum(results[name, iso, run, quantity] for iso in isos)
                    for run in ("today", "E", "E_population", "E_income", "H", "B")
                }
                ratio = {run: total[run] / total["today"] for run in total if run != "today"}
                ratio["overlap"] = ratio["B"] / (ratio["E"] * ratio["H"])
                for run, draws in ratio.items():
                    band = scenarios.band(draws)
                    rows.append(
                        {"case": name, "ISO": area, "path_year": years[name], "quantity": quantity, "run": run}
                        | {"ratio": band["median"], "ratio_lb": band["lb"], "ratio_ub": band["ub"]}
                    )
    table = pl.DataFrame(rows)
    if count_fit is not None:
        table.filter(pl.col("quantity") == "events").write_csv(out, float_precision=4)
        return

    # H must be the table already published.
    saved = pl.read_csv(SAVED, infer_schema_length=None).filter(pl.col("variant") == "central")
    saved = saved.with_columns(quantity=pl.col("quantity").replace({"loss_b_musd": "loss"}), run=pl.lit("H")).select(
        "case", "ISO", "quantity", "run", published="ratio"
    )
    check = table.join(saved, on=["case", "ISO", "quantity", "run"], how="inner")
    gap = float((check["ratio"] - check["published"]).abs().max())
    assert check.height == len(CASES) * len(members) * 2 and gap < 1e-3, f"{check.height} rows, largest gap {gap}"
    print(f"H against the published table: {check.height} rows, largest gap {gap:.2g}", flush=True)

    table.write_csv(RESULTS / "scenarios_ssp.csv", float_precision=4)
    pl.concat(crossing).write_csv(RESULTS / "crossing_years.csv")
    # Cut from the SSP database, so kept out of git (see ssp_paths.py).
    pl.DataFrame(path_rows).write_csv(ssp_paths.TABLE.parent / "ssp_growth_factors.csv", float_precision=4)
    pl.DataFrame(range_rows).write_csv(RESULTS / "range_checks.csv", float_precision=4)
    pl.DataFrame(square_rows).write_csv(RESULTS / "gdp_square.csv", float_precision=4)


if __name__ == "__main__":
    main()
