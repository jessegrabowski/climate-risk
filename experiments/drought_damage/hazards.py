"""
Task 8 Dec, part (b), step 3: crop-season drought hazards per country and harvest year.

Season: per country, the 6 consecutive calendar months (circular) with the most ERA5 rain on average, 1981-2023. The harvest
year of a season is the year of its last month. (The task asked for the "6 wettest months"; consecutive months keep a season
a season. No crop calendar is used.)
Indices from ``monthly.py`` country series:
    SPEI-3 / SPEI-6   water balance rain minus Thornthwaite evapotranspiration, rolling sums, log-logistic (Singh 1993,
                      probability-weighted moments) per calendar month, standard normal scores
    SPI-3 / SPI-6     rain only, gamma, ``climate_risk.data.drought_stats.spi``
    soil              ERA5-Land layer-1 soil-moisture anomaly
Hazard per year: lowest SPEI-3 (SPI-3) over the 3-month windows lying inside the season; SPEI-6 (SPI-6) of the window ending at
season end; lowest soil anomaly in the season. Each z-scored within country over 1981-2023. ``_next`` columns are next year's
hazard (placebo). Indices are fitted on all years 1979-2023 (as in the occurrence model).

Usage: ``pixi run python -I experiments/drought_damage/hazards.py`` (no raw files read, only the processed table)
Output: results/2026-12-08-drought-damage/hazards.parquet, seasons.csv
"""

from pathlib import Path

import numpy as np
import polars as pl

from scipy.special import gamma as gamma_fn
from scipy.stats import norm

from climate_risk.data import drought_stats as ds

TABLE = Path("data/processed/covariates/drought/crop_monthly.parquet")
OUT = Path("results/2026-12-08-drought-damage")
YEARS = (1981, 2023)


def loglogistic_scores(totals: np.ndarray) -> np.ndarray:
    """Standard normal scores of one calendar month's totals (one per year; NaN allowed) under a 3-parameter log-logistic."""
    out = np.full(totals.shape, np.nan)
    ok = np.isfinite(totals)
    x = np.sort(totals[ok])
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
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = (totals[ok] - gam) / alpha
        cdf = 1.0 / (1.0 + ratio ** (-beta))
    out[ok] = np.clip(norm.ppf(np.clip(cdf, 1e-6, 1 - 1e-6)), -3.5, 3.5)
    return out


def spei(balance: np.ndarray, window: int) -> np.ndarray:
    totals = ds.rolling_sum(balance[:, None], window)[:, 0]
    out = np.full(totals.shape, np.nan)
    for m in range(12):
        out[m::12] = loglogistic_scores(totals[m::12])
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pl.read_parquet(TABLE).sort("ISO", "year", "month")
    rows, seasons = [], []
    for iso in table["ISO"].unique(maintain_order=True):
        mine = table.filter(pl.col("ISO") == iso)
        assert mine["year"].min() == 1979 and mine.height % 12 == 0
        p, pet, soil = (mine[c].to_numpy() for c in ("p_mm", "pet_mm", "soil_anom"))
        index = {
            "spei3": spei(p - pet, 3),
            "spei6": spei(p - pet, 6),
            "spi3": ds.spi(p[:, None], 3)[:, 0],
            "spi6": ds.spi(p[:, None], 6)[:, 0],
            "soil": soil,
        }
        recent = mine.filter(pl.col("year").is_between(*YEARS))
        clim = recent.group_by("month").agg(pl.col("p_mm").mean()).sort("month")["p_mm"].to_numpy()
        sums = np.array([clim[(np.arange(6) + s) % 12].sum() for s in range(12)])
        start = int(np.argmax(sums))  # zero-based first month
        end = (start + 5) % 12
        seasons.append(
            {
                "ISO": iso,
                "first_month": start + 1,
                "last_month": end + 1,
                "season_rain_share": float(sums[start] / clim.sum()),
            }
        )
        for year in range(YEARS[0], YEARS[1] + 1):
            last = (year - 1979) * 12 + end  # index of the season's last month
            first = last - 5
            row = {"ISO": iso, "year": year}
            for name, series in index.items():
                if name in ("spei6", "spi6"):
                    row[f"{name}_end"] = series[last]
                elif name == "soil":
                    row["soil_min"] = (
                        np.nanmin(series[first : last + 1]) if np.isfinite(series[first : last + 1]).any() else np.nan
                    )
                else:
                    row[f"{name}_min"] = np.nanmin(series[first + 2 : last + 1])
            rows.append(row)
    hazards = pl.DataFrame(rows, nan_to_null=True)
    names = ["spei3_min", "spei6_end", "spi3_min", "spi6_end", "soil_min"]
    hazards = hazards.with_columns(
        [((pl.col(n) - pl.col(n).mean().over("ISO")) / pl.col(n).std().over("ISO")).alias(f"z_{n}") for n in names]
    ).sort("ISO", "year")
    nxt = hazards.select(
        "ISO", (pl.col("year") - 1).alias("year"), *[pl.col(f"z_{n}").alias(f"z_{n}_next") for n in names]
    )
    hazards = hazards.join(nxt, on=["ISO", "year"], how="left")
    hazards.write_parquet(OUT / "hazards.parquet")
    pl.DataFrame(seasons).write_csv(OUT / "seasons.csv")
    print(pl.DataFrame(seasons))
    print(hazards.group_by("ISO").agg([pl.col(f"z_{n}").null_count().alias(n) for n in names]))


if __name__ == "__main__":
    main()
