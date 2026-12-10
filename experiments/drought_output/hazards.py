"""
Task 9 Dec, section 3, step 2: growing-season drought hazards per country and output year, as within-country z-scores.

Input: ``monthly_global.py`` country series. Indices on the country water balance (rain minus Thornthwaite evapotranspiration), rolling
sums, log-logistic per calendar month (Singh 1993, as ``drought_damage/hazards.py``), fitted on the reference years 1979-2023 and
scored for all years to 2024 (so 2024 does not move any earlier value, and is out of sample).
Season: per country the 6 consecutive calendar months (circular) with the most ERA5 rain on average over 1981-2023. No crop calendar
was usable on 8 Dec and no cropland layer is in the repo, so countries are weighted by area. ``season_rain_share`` is the share of
annual rain in those months (about 0.5 means no real season: the window is then arbitrary).
Timing rule (all countries): the output year is the calendar year in which the season ends. Morocco and Zambia (November-April) are
therefore tied to the spring of the output year, as winter cereals are; monsoon countries (May-October) to the same year.

Hazards per country-year (negative = drier), each z-scored within the country with its 1981-2023 mean and sd (2024 is scored against them):
    spei3_min   lowest SPEI-3 among the 3-month windows lying inside the season
    spei6_end   SPEI-6 ending at season end        spei12_end  SPEI-12 ending at season end
    spei24_end  SPEI-24 ending at season end       spei36_end  SPEI-36 ending at season end   (multi-year dryness)
    soil_min    lowest soil-moisture anomaly in the season
    spei6_lag1, spei6_lag2   last year's and the year before last's spei6_end (separate terms)
    *_next      next year's value of each (placebo)
Also aridity (mean annual rain / mean annual evapotranspiration, 1981-2023) and its tercile across countries.

Usage: ``pixi run python -I experiments/drought_output/hazards.py``
Output: data/processed/drought_output/hazards.parquet, results/2026-12-09-drought-output/seasons.csv
"""

from pathlib import Path

import numpy as np
import polars as pl

from scipy.special import gamma as gamma_fn
from scipy.stats import norm

from climate_risk.data import drought_stats as ds

PROCESSED = Path("data/processed/drought_output")
RESULTS = Path("results/2026-12-09-drought-output")
BASE_YEARS = (1981, 2023)  # reference period: index fits, season climatology, aridity, z-score mean and sd
YEARS = (1981, 2024)
FIRST_YEAR = 1979
BASE = ["spei3_min", "spei6_end", "spei12_end", "spei24_end", "spei36_end", "soil_min"]
Z_COLUMNS = [*BASE, "spei6_lag1", "spei6_lag2"]
CASES = ["MAR", "ZMB", "IND", "BFA", "LAO", "NPL", "CRI"]


def loglogistic_ref(fit: np.ndarray, totals: np.ndarray) -> np.ndarray:
    """Standard normal scores of ``totals`` under a log-logistic fitted (probability-weighted moments) to ``fit`` (NaN allowed)."""
    out = np.full(totals.shape, np.nan)
    x = np.sort(fit[np.isfinite(fit)])
    n = len(x)
    if n < 15:
        return out
    i = np.arange(1, n + 1)
    w0 = x.mean()
    w1 = np.sum((n - i) / (n - 1) * x) / n
    w2 = np.sum((n - i) * (n - i - 1) / ((n - 1) * (n - 2)) * x) / n
    beta = (2 * w1 - w0) / (6 * w1 - w0 - 6 * w2)
    g = gamma_fn(1 + 1 / beta) * gamma_fn(1 - 1 / beta)
    alpha = (w0 - 2 * w1) * beta / g
    gam = w0 - alpha * g
    ok = np.isfinite(totals)
    with np.errstate(invalid="ignore", divide="ignore"):
        cdf = 1.0 / (1.0 + ((totals[ok] - gam) / alpha) ** (-beta))
    out[ok] = np.clip(norm.ppf(np.clip(cdf, 1e-6, 1 - 1e-6)), -3.5, 3.5)
    return out


def spei(balance: np.ndarray, window: int) -> np.ndarray:
    """SPEI of every month: the log-logistic of each calendar month is fitted on the reference years only."""
    totals = ds.rolling_sum(balance[:, None], window)[:, 0]
    out = np.full(totals.shape, np.nan)
    n_ref = (BASE_YEARS[1] - FIRST_YEAR + 1) * 12
    for m in range(12):
        out[m::12] = loglogistic_ref(totals[m:n_ref:12], totals[m::12])
    return out


def country_hazards(mine: pl.DataFrame) -> tuple[list[dict], dict]:
    p, pet, soil = (mine[c].to_numpy() for c in ("p_mm", "pet_mm", "soil_anom"))
    balance = p - pet
    index = {k: spei(balance, k) for k in (3, 6, 12, 24, 36)}
    recent = mine.filter(pl.col("year").is_between(*BASE_YEARS))
    clim = recent.group_by("month").agg(pl.col("p_mm").mean()).sort("month")["p_mm"].to_numpy()
    sums = np.array([clim[(np.arange(6) + s) % 12].sum() for s in range(12)])
    start = int(np.argmax(sums))
    end = (start + 5) % 12
    info = {
        "first_month": start + 1,
        "last_month": end + 1,
        "wraps_year_end": start + 5 > 11,
        "season_rain_share": float(sums[start] / clim.sum()),
        "aridity": float(recent["p_mm"].sum() / recent["pet_mm"].sum()) if recent["pet_mm"].sum() > 0 else float("nan"),
    }
    rows = []
    for year in range(YEARS[0], YEARS[1] + 1):
        last = (year - FIRST_YEAR) * 12 + end
        first = last - 5
        window = soil[first : last + 1]
        rows.append(
            {
                "year": year,
                "spei3_min": float(np.nanmin(index[3][first + 2 : last + 1])),
                "spei6_end": float(index[6][last]),
                "spei12_end": float(index[12][last]),
                "spei24_end": float(index[24][last]),
                "spei36_end": float(index[36][last]),
                "soil_min": float(np.nanmin(window)) if np.isfinite(window).any() else float("nan"),
            }
        )
    return rows, info


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pl.read_parquet(PROCESSED / "country_monthly.parquet").sort("ISO", "year", "month")
    complete = table.group_by("ISO").agg(
        pl.col("p_mm").null_count().alias("p_null"),
        pl.col("pet_mm").null_count().alias("pet_null"),
        pl.len().alias("n"),
    )
    keep = complete.filter(
        (pl.col("p_null") == 0) & (pl.col("pet_null") == 0) & (pl.col("n") == (YEARS[1] - FIRST_YEAR + 1) * 12)
    )["ISO"].to_list()
    rows, seasons = [], []
    for iso in keep:
        r, info = country_hazards(table.filter(pl.col("ISO") == iso))
        rows += [{"ISO": iso, **x} for x in r]
        seasons.append({"ISO": iso, **info})
    # NaN from python floats is not a missing value to polars (and one NaN spoils a z-score mean): make them nulls first.
    hazards = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).fill_nan(None)).sort("ISO", "year")
    hazards = hazards.with_columns(
        pl.col("spei6_end").shift(1).over("ISO").alias("spei6_lag1"),
        pl.col("spei6_end").shift(2).over("ISO").alias("spei6_lag2"),
    )
    ref = pl.col("year") <= BASE_YEARS[1]
    z = [
        ((pl.col(c) - pl.col(c).filter(ref).mean().over("ISO")) / pl.col(c).filter(ref).std().over("ISO")).alias(
            f"z_{c}"
        )
        for c in Z_COLUMNS
    ]
    hazards = hazards.with_columns(z)
    nxt = hazards.select(
        "ISO",
        (pl.col("year") - 1).alias("year"),
        *[pl.col(f"z_{c}").alias(f"z_{c}_next") for c in [*BASE, "spei6_lag1", "spei6_lag2"]],
    )
    hazards = hazards.join(nxt, on=["ISO", "year"], how="left")
    season = (
        pl.DataFrame(seasons)
        .with_columns(
            pl.col("aridity").rank().alias("_rank"),
            pl.col("aridity").is_not_nan().sum().alias("_n"),
        )
        .with_columns(
            pl.when(pl.col("_rank") <= pl.col("_n") / 3)
            .then(pl.lit("arid"))
            .when(pl.col("_rank") <= 2 * pl.col("_n") / 3)
            .then(pl.lit("middle"))
            .otherwise(pl.lit("humid"))
            .alias("aridity_tercile")
        )
        .drop("_rank", "_n")
    )
    hazards.join(season.select("ISO", "aridity", "aridity_tercile"), on="ISO").write_parquet(
        PROCESSED / "hazards.parquet"
    )
    season.write_csv(RESULTS / "seasons.csv")
    pl.Config.set_tbl_rows(20)
    print(
        "countries:",
        len(keep),
        "of",
        table["ISO"].n_unique(),
        "| without complete monthly rain and evapotranspiration:",
        sorted(set(table["ISO"].unique()) - set(keep))[:15],
    )
    print(season.filter(pl.col("ISO").is_in(CASES)))
    print(season.group_by("first_month", "last_month").len().sort("len", descending=True).head(8))
    print(
        "season_rain_share below 0.6:",
        season.filter(pl.col("season_rain_share") < 0.6).height,
        "| aridity terciles:",
        season.group_by("aridity_tercile").len().to_dicts(),
    )
    print(hazards.select([pl.col(f"z_{c}").null_count().alias(c) for c in Z_COLUMNS]))


if __name__ == "__main__":
    main()
