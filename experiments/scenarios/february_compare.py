"""
Laos beside the February 2026 paper (task 1 Dec, part B6): our model for 2055 on the paper's population and GDP path.

The paper's saved fits and forecast files are not in the repository, so its numbers are quoted from its table
(``return_years_lao.tex``), not rerun. Its population and GDP-per-capita path is read off its figure
``time_series_pred_lao.png`` (reading error about 0.05 million people and 40 US$), and applied here as growth from
2018 to 2055 on our observed 2018 values, as the paper compares those two years.

Ours: expected yearly priced loss and simulated yearly losses (loss version b), weather of 1981-2023 either as observed
or moved to the SSP2-4.5 warming of about 2055; recording held at 2023 throughout.

Needs ``ssp_paths.py``'s download. Usage: ``pixi run python experiments/scenarios/february_compare.py``
"""

from pathlib import Path

import economy
import numpy as np
import polars as pl
import project as scenarios
import ssp_paths

from scipy.special import expit

RESULTS = Path("results/2026-12-01-ssp-exposure")
# Read off the paper's figure: population in millions and GDP per capita in its US$.
PAPER_PATH = {2018: (7.13, 2550.0), 2055: (10.77, 1665.0)}
# The paper's Table "Return Years Lao", million 2025 US$: (2018, 2055).
PAPER_LOSS = {4: (3.47, 13.53), 10: (52.44, 117.28), 50: (581.92, 997.77), 100: (1195.83, 2133.86)}
YEAR, ISO = 2055, "LAO"


def main() -> None:
    panel = scenarios.build_panel()
    known = set(panel["ISO"].unique())
    pool = sorted(set(scenarios.CASE_COUNTRIES) | set(scenarios.SEA) & known)
    follow = float(np.polyfit(panel[scenarios.RAIN].to_numpy(), panel[scenarios.FLOW].to_numpy(), 1)[0])
    size = scenarios.LossSize(panel, skewed_by_size=True)
    chance = scenarios.Linear(scenarios.IDATA / "all_occurrence_b.nc", panel, scenarios.DAMAGE)

    # SSP2-4.5 warming in 2055, linear between the mid-years of the two CMIP6 windows.
    medians = pl.read_csv(ssp_paths.EMULATOR / "warming_by_scenario.csv").filter(pl.col("scenario") == "ssp245")
    near, far = medians.sort("window")["above_1850_1900"].to_list()
    level = near + (YEAR - 2050) / 40 * (far - near)
    case = scenarios.climate_cases(levels=(level,))[0]
    rng = np.random.default_rng(1)
    models = scenarios.usable_models(case["rain"], pool, ["dz", "rel_change_mean"])
    picked = [models[i] for i in rng.integers(0, len(models), scenarios.DRAWS)]
    storms = scenarios.emulator.Storms()
    ratios = {key: storms.ratios(case["storm_warming"], k) for key, k in (("median", 2), ("p05", 0), ("p95", 4))}

    mine = panel.filter(pl.col("ISO") == ISO).sort("year")

    def observed_at(year: int) -> dict[str, np.ndarray]:
        now = mine.filter(pl.col("year") == year)
        columns = {f: mine[f].to_numpy() for f in {*scenarios.FREQUENCY, *scenarios.DAMAGE}}
        hazards = {scenarios.RAIN, scenarios.TC, scenarios.TC_RAIN, scenarios.FLOW}
        for control in set(scenarios.FREQUENCY + scenarios.DAMAGE) - hazards:
            columns[control] = np.full(mine.height, now[control][0])
        return columns

    then, today = observed_at(2018), observed_at(scenarios.NOW)
    population, income = (PAPER_PATH[YEAR][k] / PAPER_PATH[2018][k] for k in (0, 1))
    table = ssp_paths.read_table()
    ssp = [ssp_paths.growth(table, ISO, "SSP2", q, YEAR) for q in ("population", "gdp_per_capita")]

    def warm(columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return scenarios.shift_weather(case, ISO, columns, picked, ratios, "central", follow)[0]

    runs = {
        "2018": then,
        "2055 paper path, weather as observed": economy.moved(then, population, income),
        "2018 people and income, 2055 weather": warm(then),
        "2055 paper path and 2055 weather": warm(economy.moved(then, population, income)),
        "2023": today,
        "2055 SSP2 path and 2055 weather": warm(economy.moved(today, *ssp)),
    }
    rows = []
    for name, columns in runs.items():
        loss_size = size(ISO, columns)
        p = expit(chance(ISO, columns))
        expected = (p * scenarios.tail.expected_size(loss_size)).mean(axis=1) / 1000
        draw = np.random.default_rng(2)
        row = draw.integers(0, mine.height, (scenarios.DRAWS, scenarios.YEARS_PER_DRAW))
        losses = scenarios.simulate_years(draw, p, loss_size, row, True)
        record = {"run": name} | {f"expected_{k}_musd": v for k, v in scenarios.band(expected).items()}
        record |= {f"once_in_{n}_musd": float(np.quantile(losses, 1 - 1 / n)) for n in PAPER_LOSS}
        rows.append(record)
        print(name, {k: round(v, 1) for k, v in record.items() if k != "run"}, flush=True)
    pl.DataFrame(rows).write_csv(RESULTS / "february_ours.csv", float_precision=3)
    pl.DataFrame(
        [{"once_in_years": n, "paper_2018_musd": a, "paper_2055_musd": b} for n, (a, b) in PAPER_LOSS.items()]
    ).write_csv(RESULTS / "february_paper.csv")
    pl.DataFrame(
        [
            {
                "warming_2055_above_1850_1900": level,
                "paper_population_growth_2018_2055": population,
                "paper_gdp_per_capita_growth_2018_2055": income,
                "ssp2_population_growth_2023_2055": ssp[0],
                "ssp2_gdp_per_capita_growth_2023_2055": ssp[1],
                "our_population_2018": float(np.exp(then[economy.POPULATION][0])),
                "our_gdp_per_capita_2018": float(np.exp(then[economy.GDP][0])),
            }
        ]
    ).write_csv(RESULTS / "february_settings.csv", float_precision=4)


if __name__ == "__main__":
    main()
