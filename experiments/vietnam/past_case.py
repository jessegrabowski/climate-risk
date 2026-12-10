"""
Climate case for any target year 1995-2100 by the delta method (task 7 Dec b).

``climate_years.delta_case`` accepts only 2024-2100 and its saved warming table starts in 2015. This version takes the
window Y-9..Y+10 for any year, and for windows that start before 2015 it adds the models' historical global warming
(to 2014, against their own 1995-2014, as in ``climate_years.build_warming``). Rain already holds the historical
runs. Everything is measured from the window centred on 2023 (2014-2033), so a past year's change is negative (cooler,
usually drier) and 2023 stays the observed weather. For years from 2024 on it reproduces ``delta_case`` (checked by
``check``). Past windows that cross 2014 use the chosen SSP for 2015 onward; they hardly depend on it.
"""

import sys

from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fiscal"))
sys.path.insert(0, str(HERE.parent / "main_spec"))

import climate_years as cy

from climate_risk.data import cmip6_tas

PAST_FIRST = 1995


def historical_warming() -> pl.DataFrame:
    rows = []
    for history in sorted(cmip6_tas.raw_directory(cy.CACHE).glob("*_historical.zip")):
        model = history.stem.removesuffix("_historical")
        _, past = cmip6_tas.read_global_mean(history)
        base = float(past.sel(year=slice(*cy.BASE)).mean())
        rows += [
            {"model": model, "year": int(y), "anomaly": float(v) - base}
            for y, v in zip(past["year"].to_numpy(), past.to_numpy(), strict=True)
            if y <= cy.BASE[1]
        ]
    return pl.DataFrame(rows)


def case(year: int, ssp: int, history: pl.DataFrame | None = None) -> dict:
    if not 2000 <= year <= cy.END:  # windows need 15 years of the data, which start in 1995
        raise ValueError(f"year {year} outside 2000-{cy.END}")
    history = historical_warming() if history is None else history
    experiment = cy.SCENARIOS[ssp]
    centre = min(year, cy.LAST_CENTRE)
    first, last = centre - 9, centre + 10
    ref_first, ref_last = cy.NOW - 9, cy.NOW + 10
    scenario = pl.read_parquet(cy.WARMING_YEARLY).filter(pl.col("experiment") == experiment).select(history.columns)
    series = pl.concat([history, scenario])

    def window(a: int, b: int, name: str, source: pl.DataFrame = series) -> pl.DataFrame:
        part = (
            source.filter(pl.col("year").is_between(a, b))
            .group_by("model")
            .agg(pl.len().alias("cnt"), pl.col("anomaly").mean().alias(name))
        )
        return part.filter(pl.col("cnt") >= 15).drop("cnt")

    change = window(first, last, "a").join(
        window(ref_first, ref_last, "n", scenario), on="model"
    )  # 2023 window from the scenario run only, as delta_case
    change = change.with_columns(delta=pl.col("a") - pl.col("n"))
    base = pl.read_csv(cy.EMULATOR / "baselines.csv")
    era5 = (
        pl.read_parquet(cy.COUNTRY_TABLE)
        .filter(pl.col("year").is_between(*cy.ERA5_BASELINE))
        .group_by("ISO")
        .agg(era5_mean=pl.col("rx5day_popmean").mean(), era5_sd=pl.col("rx5day_popmean").std())
    )
    table = pl.read_parquet(cy.RAIN_YEARLY)
    now = cy.window_means(table, experiment, ref_first, ref_last, ["rx5day"]).rename({"rx5day": "rx5day_now"})
    rain = (
        cy.window_means(table, experiment, first, last, ["rx5day"])
        .join(now, on=["ISO", "model"])
        .join(era5, on="ISO")
        .with_columns(rel_change_mean=pl.col("rx5day") / pl.col("rx5day_now") - 1)
        .with_columns(dz=pl.col("era5_mean") * pl.col("rel_change_mean") / pl.col("era5_sd"))
        .select("ISO", "model", "dz", "rel_change_mean")
    )
    return {
        "case": f"SSP{ssp} {year}",
        "year": year,
        "ssp": ssp,
        "window": f"{first}-{last}",
        "window_held_at_2081_2100": year > cy.LAST_CENTRE,
        "warming": float(change["a"].median()) + base["warming_1995_2014"][0],
        "warming_models": change.height,
        "storm_warming": float(change["delta"].median()),
        "baseline_window": f"{ref_first}-{ref_last}",
        "method": "delta",
        "rain": rain,
        "spi": None,
    }


def check() -> None:
    """Years from 2024 on must equal ``delta_case``."""
    for year, ssp in ((2030, 2), (2055, 5)):
        mine, theirs = case(year, ssp), cy.delta_case(year, ssp)
        assert abs(mine["storm_warming"] - theirs["storm_warming"]) < 1e-9, (
            year,
            mine["storm_warming"],
            theirs["storm_warming"],
        )
        a = mine["rain"].sort("ISO", "model")
        b = theirs["rain"].sort("ISO", "model")
        assert a.equals(b), year
    print("past_case matches delta_case for 2030 SSP2 and 2055 SSP5")


if __name__ == "__main__":
    check()
    for y in (2000, 2010, 2018):
        c = case(y, 2)
        v = c["rain"].filter(pl.col("ISO") == "VNM")
        print(
            y,
            c["window"],
            "storm_warming %.3f" % c["storm_warming"],
            "models",
            c["warming_models"],
            "VNM rain models",
            v.height,
            "median rel change %.4f" % v["rel_change_mean"].median(),
            "dz %.3f" % v["dz"].median(),
        )
