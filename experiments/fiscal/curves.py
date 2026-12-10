"""
Yearly loss curves for a target year and SSP (task 1 Dec b, step 5).

For each posterior draw: the chance and size of a priced loss in every observed weather year of the country, with the
weather moved to the target year's climate (one CMIP6 model per draw) and population and GDP per capita moved along the
SSP path from 2023. The yearly loss distribution of that draw is the average over the weather years, so its levels are
solved exactly (no simulation). For a region (several countries) the yearly totals are simulated with a shared weather
year. Reported per level: the headline, the level of the pooled predictive distribution (all draws and climate models), and for
the band only the median and 89% range of the per-draw curves. The weather is the observed 1981-2023 weather moved by the
CMIP6 change from the 20-year window centred on 2023 to the one centred on the target year (delta method), so 2023 is the
observed weather.

"once in N years" is the loss exceeded with chance 1/N in a year; 0 where a priced loss is rarer than that.
Money: constant 2025 US$, the price base of EM-DAT's adjusted losses (its CPI column is 100 in 2025). GDP of the year:
the panel's 2023 GDP (World Bank, constant 2015 US$) moved along the SSP path and put into 2025 prices with the US
price index in the same EM-DAT file. The recording effect is held at its last fitted year (2023): the curve is of
losses as EM-DAT would record them today.
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit, ndtr, owens_t

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scenarios"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))

import economy
import project as scenarios
import ssp_paths

from spec import DAMAGE, IDATA, load_experiment

climate_years = load_experiment("fiscal", "climate_years", "climate_years")
tail = scenarios.tail
FITS = Path("data/idata/fiscal")
RESULTS = Path("results/2026-12-01b-fiscal-curves")
PERIODS = (2, 4, 5, 10, 20, 50, 100, 200, 250, 500)  # 4 added 7 Dec (task b: the OECD table has a 4-year level)
US_PRICES_2025_OVER_2015 = 100.0 / 73.6208  # EM-DAT file of 2026-08-28, mean CPI of the 2015 rows
REGION_YEARS = 10_000  # simulated years per draw for a region
FIRST_RECENT = 1990
SPEC_V2 = Path("data/idata/spec-v2")  # task 2 Dec c: size model with location prior N(12, 3); chance fit unchanged
# (size fit, chance fit, first row year) of each damage candidate; "train" fits end in 2010.
CANDIDATES = {
    "i": {
        "all": (IDATA / "size_skewed_by_size_all.nc", IDATA / "all_occurrence_b.nc", 1981),
        "train": (IDATA / "size_skewed_by_size_train.nc", IDATA / "forecast_occurrence_b.nc", 1990),
    },
    "ii": {
        "all": (FITS / "size_ii_all.nc", FITS / "occurrence_b_1990.nc", FIRST_RECENT),
        "train": (IDATA / "size_skewed_by_size_train.nc", IDATA / "forecast_occurrence_b.nc", 1990),
    },
    "iii": {
        "all": (FITS / "size_iii_all.nc", FITS / "occurrence_b_1990.nc", FIRST_RECENT),
        "train": (FITS / "size_iii_train.nc", IDATA / "forecast_occurrence_b.nc", 1990),
    },
}


def chosen() -> tuple[str, bool]:
    """The damage candidate to use and whether it passed all three rules (step 3's verdict)."""
    verdict = pl.read_csv(RESULTS / "step3_verdict.csv")
    passing = verdict.filter(pl.col("passes_all")).sort("held_out_log_score_2011_23", descending=True)
    return (passing["candidate"][0], True) if passing.height else ("i", False)


class Damage:
    """Chance and size of a priced loss from one candidate's fits, for draws x rows of covariates."""

    def __init__(self, candidate: str, scaling_rows: pl.DataFrame, sample: str = "all", spec: str = "v1") -> None:
        size_path, chance_path, first = CANDIDATES[candidate][sample]
        if spec == "v2":
            if candidate != "i" or sample != "all":
                raise SystemExit("spec v2 exists for damage candidate i fitted on all rows only")
            size_path = SPEC_V2 / "size_skewed_by_size_all.nc"
        rows = scaling_rows.filter(pl.col("year") >= first)
        year = scenarios.NOW if sample == "all" else int(rows["year"].max())
        self.per_country = candidate == "iii"
        self.size = scenarios.Linear(size_path, rows, DAMAGE, ("sigma", "spread_slope", "skew"), year=year)
        self.chance = scenarios.Linear(chance_path, rows, DAMAGE, year=year)
        self.own_spread = None
        if self.per_country:  # indexed by country, so read apart from the scalar terms
            with xr.open_datatree(size_path) as idata:
                self.own_spread = scenarios.thin(idata, ["country_spread"])["country_spread"].transpose("s", "ISO")

    def __call__(self, iso: str, columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """``p``, and location, spread and skew of ln(loss in thousand US$), each draws x rows (or broadcastable)."""
        mu = np.maximum(np.logaddexp(0.0, self.size(iso, columns)), scenarios.MIN_MU)
        slope = self.size.extra["spread_slope"][:, None]
        spread = self.size.extra["sigma"][:, None] * np.exp(slope * (np.clip(mu, *tail.SPAN) - tail.CENTRE))
        if self.own_spread is not None:
            spread = spread * np.exp(self.own_spread.sel(ISO=iso).to_numpy())[:, None]
        alpha = self.size.extra["skew"][:, None]
        return {"p": expit(self.chance(iso, columns)), "mu": mu, "spread": spread, "alpha": alpha}


def exceedance(d: dict[str, np.ndarray], ln_loss: np.ndarray) -> np.ndarray:
    """Per draw, the chance that the year's loss exceeds exp(``ln_loss``) (thousand US$); one value per draw."""
    z = (ln_loss[:, None] - d["mu"]) / d["spread"]
    below = ndtr(z) - 2 * owens_t(z, np.broadcast_to(d["alpha"], z.shape))
    return (d["p"] * np.clip(1 - below, 0.0, 1.0)).mean(axis=1)


def solve(chance_above, draws: int, target: float, any_loss: np.ndarray) -> np.ndarray:
    """Per draw, the loss (thousand US$) exceeded with chance ``target``, by bisection on its logarithm; 0 if rarer."""
    low, high = np.full(draws, -15.0), np.full(draws, 45.0)
    for _ in range(60):
        middle = (low + high) / 2
        above = chance_above(middle) > target
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    return np.where(any_loss > target, np.exp((low + high) / 2), 0.0)


def country_levels(d: dict[str, np.ndarray]) -> dict[str, dict]:
    """Per quantity: thousand-US$ values per draw, and the pooled predictive value."""
    draws = len(d["mu"])
    any_loss = d["p"].mean(axis=1) * np.ones(draws)
    out = {}
    for period in PERIODS:
        per_draw = solve(lambda u: exceedance(d, u), draws, 1 / period, any_loss)
        pooled = solve(
            lambda u: np.array([exceedance(d, np.full(draws, u[0])).mean()]),
            1,
            1 / period,
            np.array([any_loss.mean()]),
        )
        out[f"once_in_{period}"] = {"draws": per_draw, "predictive": float(pooled[0])}
    expected = (d["p"] * tail.expected_size(d)).mean(axis=1) * np.ones(draws)
    out["expected"] = {"draws": expected, "predictive": float(expected.mean())}
    return out


def region_levels(members: list[tuple[np.ndarray, dict[str, np.ndarray]]]) -> dict[str, dict]:
    """As ``country_levels`` for the sum over members, each given as (its row years, its distribution)."""
    draws = len(members[0][1]["mu"])
    first, last = min(y.min() for y, _ in members), max(y.max() for y, _ in members)
    rng = np.random.default_rng(5)
    shared = rng.integers(first, last + 1, (draws, REGION_YEARS))
    totals = np.zeros(shared.shape)
    expected = np.zeros(draws)
    for number, (years, d) in enumerate(members):
        own = np.random.default_rng([6, number])
        position = np.full(last - first + 1, -1)
        position[years - first] = np.arange(len(years))
        row = position[shared - first]
        row = np.where(row >= 0, row, own.integers(0, len(years), row.shape))
        p = np.broadcast_to(d["p"], (draws, len(years)))
        size = {"mu": np.broadcast_to(d["mu"], p.shape), "spread": d["spread"], "alpha": d["alpha"]}
        totals += scenarios.simulate_years(own, p, size, row, True) * 1000  # back to thousand US$
        expected += (d["p"] * tail.expected_size(d)).mean(axis=1)
    out = {}
    for period in PERIODS:
        out[f"once_in_{period}"] = {
            "draws": np.quantile(totals, 1 - 1 / period, axis=1),
            "predictive": float(np.quantile(totals, 1 - 1 / period)),
        }
    out["expected"] = {"draws": expected, "predictive": float(expected.mean())}
    return out


class Curves:
    """Everything loaded once; ``curve`` then gives the rows of one area, year and SSP."""

    def __init__(self, countries: list[str], spec: str = "v2") -> None:
        self.candidate, self.calibrated = chosen()
        self.spec = spec
        self.panel = scenarios.build_panel()
        known = set(self.panel["ISO"].unique())
        unknown = sorted(set(countries) - known)
        if unknown:
            raise SystemExit(f"{', '.join(unknown)} not in the panel.")
        self.pool = sorted(set(scenarios.CASE_COUNTRIES) | set(scenarios.SEA) & known | set(countries))
        self.damage = Damage(self.candidate, self.panel, spec=spec)
        self.storms = scenarios.emulator.Storms()
        self.paths = ssp_paths.read_table()

    def observed(self, iso: str) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
        """Row years, the observed columns at 2023 population and income, and 2023 GDP in 2025 US$."""
        mine = self.panel.filter(pl.col("ISO") == iso).sort("year")
        now = mine.filter(pl.col("year") == scenarios.NOW)
        if now.height != 1:
            raise SystemExit(f"{iso} has no {scenarios.NOW} row in the panel.")
        columns = {f: mine[f].to_numpy() for f in {*scenarios.FREQUENCY, *DAMAGE}}
        hazards = scenarios.WEATHER
        for control in set(scenarios.FREQUENCY + DAMAGE) - hazards:
            columns[control] = np.full(mine.height, now[control][0])
        columns = scenarios.adjust_observed(iso, mine["year"].to_numpy(), columns)
        gdp = float(np.exp(now[economy.GDP][0] + now[economy.POPULATION][0])) * 1e6 * US_PRICES_2025_OVER_2015
        return mine["year"].to_numpy(), columns, gdp

    def climate(self, year: int, ssp: int) -> tuple[dict, list[str], dict]:
        case = climate_years.case_for(year, ssp)
        rng = np.random.default_rng(1)
        models = scenarios.usable_models(case["rain"], self.pool, ["dz", "rel_change_mean"])
        picked = [models[i] for i in rng.integers(0, len(models), scenarios.DRAWS)]
        ratios = {
            key: self.storms.ratios(case["storm_warming"], k) for key, k in (("median", 2), ("p05", 0), ("p95", 4))
        }
        case["rain_models"] = len(models)
        return case, picked, ratios

    def curve(
        self, area: str, members: list[str], year: int | None, ssp: int | None, econ_ssp: int | None = None
    ) -> tuple[list[dict], dict]:
        """Rows for one area; ``year`` None or 2023 is today (2023 conditions, observed weather).

        ``ssp`` sets the climate; population and income follow ``econ_ssp`` (default: the same SSP).
        """
        econ_ssp = ssp if econ_ssp is None else econ_ssp
        today = year is None or year == scenarios.NOW
        setting = {} if today else dict(zip(("case", "picked", "ratios"), self.climate(year, ssp), strict=True))
        parts, gdp = [], 0.0
        for iso in members:
            years, columns, gdp_now = self.observed(iso)
            if not today:
                population = ssp_paths.growth(self.paths, iso, f"SSP{econ_ssp}", "population", year)
                income = ssp_paths.growth(self.paths, iso, f"SSP{econ_ssp}", "gdp_per_capita", year)
                warm = scenarios.shift_weather(
                    setting["case"], iso, columns, setting["picked"], setting["ratios"], "central", 0.0
                )[0]
                columns = economy.moved(warm, population, income)
                gdp_now *= population * income
            gdp += gdp_now
            parts.append((years, self.damage(iso, columns)))
        levels = country_levels(parts[0][1]) if len(members) == 1 else region_levels(parts)
        info = {} if today else {k: v for k, v in setting["case"].items() if k not in ("rain", "spi")}
        rows = []
        for quantity, values in levels.items():
            usd = values["draws"] * 1000
            low, middle, high = np.quantile(usd, [0.055, 0.5, 0.945])
            headline = values["predictive"] * 1000
            rows.append(
                {
                    "area": area,
                    "case": "today (2023)" if today else info["case"],
                    "year": scenarios.NOW if today else year,
                    "ssp": ssp if year == scenarios.NOW else None if today else ssp,
                    "quantity": quantity,
                    # Headline: the pooled predictive (all posterior draws and climate models pooled).
                    "headline_usd2025": headline,
                    "headline_pct_gdp": headline / gdp * 100,
                    # Band only: the per-draw curves (one per posterior draw), median and 89% range across draws.
                    "perdraw_lb_usd2025": float(low),
                    "perdraw_median_usd2025": float(middle),
                    "perdraw_ub_usd2025": float(high),
                    "perdraw_lb_pct_gdp": float(low / gdp * 100),
                    "perdraw_median_pct_gdp": float(middle / gdp * 100),
                    "perdraw_ub_pct_gdp": float(high / gdp * 100),
                    "gdp_usd2025": gdp,
                    "calibration": "passed the step 3 rules" if self.calibrated else "not calibrated",
                    "damage_candidate": self.candidate,
                    "recording": "held at 2023",
                    "baseline": "delta" if not today else "observed",
                    "spec": self.spec,
                }
            )
        return rows, info
