"""
Which part of the future growth in loss comes from population, income per head, rainfall or cyclones (task of 7 Dec).

Four drivers, each switched between its 2023 value and its value in the target year and SSP: population (with density), GDP per head,
wettest-5-day rain (``rx5day``), cyclones (share of people under 34-knot winds and storm rain). River flow has no CMIP6 change, so it does
not move. All 16 combinations are evaluated; the effect of a driver is its Shapley value of the log of the loss (the average of its
marginal effect over all orders of switching on), so effects multiply to the total and shares add to 100%. Loss = expected annual loss
(EAL, exact) and, for SSP2, the 100-year level (pooled predictive). Recording held at 2023. Usage:
``pixi run python experiments/drivers/decompose.py IND|VNM``
"""

import itertools
import math
import sys

from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
for sub in ("fiscal", "scenarios", "main_spec"):
    sys.path.insert(0, str(HERE.parent / sub))

import curves

from curves import economy, scenarios, ssp_paths

OUT = Path("results/2026-12-07-drivers")
DRIVERS = ("population", "income", "rain", "cyclones")
YEARS, SSPS = (2030, 2045, 2055), (1, 2, 3, 5)


def build(base: dict, warm: dict, pop: float, inc: float, on: dict[str, bool]) -> dict:
    columns = dict(base)
    if on["rain"]:
        columns[scenarios.RAIN] = warm[scenarios.RAIN]
    if on["cyclones"]:
        columns[scenarios.TC] = warm[scenarios.TC]
        columns[scenarios.TC_RAIN] = warm[scenarios.TC_RAIN]
    return economy.moved(columns, pop if on["population"] else 1.0, inc if on["income"] else 1.0)


def shapley(values: dict[frozenset, float]) -> dict[str, float]:
    """Shapley value of each driver for ``values`` (log loss) over all subsets."""
    n = len(DRIVERS)
    out = {}
    for d in DRIVERS:
        others = [x for x in DRIVERS if x != d]
        total = 0.0
        for k in range(n):
            for subset in itertools.combinations(others, k):
                s = frozenset(subset)
                weight = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                total += weight * (values[s | {d}] - values[s])
        out[d] = total
    return out


def main(iso: str, series: str = "damage") -> None:
    """``series`` damage (dollars) or deaths / affected (people; affected also scales with population, the direct term)."""
    OUT.mkdir(parents=True, exist_ok=True)
    c = curves.Curves([iso], spec="v2")
    if series != "damage":
        sys.path.insert(0, str(HERE.parent / "people"))
        import india as people

        c.damage = people.PeopleDamage(series, c.panel)
    direct = series == "affected"
    _, base, _ = c.observed(iso)
    rows = []
    for year in YEARS:
        for ssp in SSPS:
            case, picked, ratios = c.climate(year, ssp)
            warm = scenarios.shift_weather(case, iso, base, picked, ratios, "central", 0.0)[0]
            pop = ssp_paths.growth(c.paths, iso, f"SSP{ssp}", "population", year)
            inc = ssp_paths.growth(c.paths, iso, f"SSP{ssp}", "gdp_per_capita", year)
            for metric in ("EAL", "100-year") if ssp == 2 else ("EAL",):
                values = {}
                for k in range(len(DRIVERS) + 1):
                    for subset in itertools.combinations(DRIVERS, k):
                        on = {d: d in subset for d in DRIVERS}
                        lv = (
                            curves.country_levels(c.damage(iso, build(base, warm, pop, inc, on)))
                            if metric == "100-year"
                            else None
                        )
                        if metric == "EAL":
                            parts = c.damage(iso, build(base, warm, pop, inc, on))
                            value = float((parts["p"] * curves.tail.expected_size(parts)).mean())
                        else:
                            value = lv["once_in_100"]["predictive"]
                        values[frozenset(subset)] = math.log(value) + (
                            math.log(pop) if direct and on["population"] else 0.0
                        )
                effect = shapley(values)
                total = values[frozenset(DRIVERS)] - values[frozenset()]
                rows.append(
                    {
                        "iso": iso,
                        "year": year,
                        "ssp": ssp,
                        "metric": metric,
                        "population_growth": pop,
                        "income_growth": inc,
                        "loss_2023_busd": math.exp(values[frozenset()]) / 1e6,
                        "loss_target_busd": math.exp(values[frozenset(DRIVERS)]) / 1e6,
                        "total_ratio": math.exp(total),
                    }
                    | {f"{d}_ratio": math.exp(effect[d]) for d in DRIVERS}
                    | {f"{d}_share": effect[d] / total for d in DRIVERS}
                )
                print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    name = f"{iso.lower()}-drivers.csv" if series == "damage" else f"{iso.lower()}-{series}-drivers.csv"
    pl.DataFrame(rows).write_csv(OUT / name, float_precision=4)


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:])
