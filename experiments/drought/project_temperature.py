"""
Projected chance of a recorded drought start with temperature or evaporative demand in the model (drought tab, 8 Dec).

Three versions of the global drought occurrence model of ``temperature.py`` (same rows, same year effect held at 2023):
    rain_only   lowest SPI-3, SPI-12 and last year's SPI-12 (as the live tab)
    rain_t2m    plus yearly population-weighted air temperature
    rain_pet    plus yearly evaporative demand (``pet_annual``)

Baseline "today": each country's observed 1981-2023 weather years, with temperature (and evaporative demand) moved to the
2023 level along the country's own linear trend over those years, so that 1981 is not a cooler "today" than 2023. A case then
moves the weather by one CMIP6 model's change (delta method, window centred on the target year against 2014-2033):
the lowest SPI-3 and SPI-12 (as before), air temperature, and evaporative demand by the country's own historical slope
of evaporative demand on temperature. The same model is paired with the same posterior draw index in all three versions, so
differences between them are not sampling noise.

Needs: temperature.py (fits), multi/tas_country_years.py, fiscal/climate_years.py ``drought`` and ``warming``.
Usage: ``pixi run python experiments/drought/project_temperature.py ISO [ISO ...]``
Output: results/2026-12-08-drought-temperature/projection.csv, inputs.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit

HERE = Path(__file__).resolve().parent
for sub in ("fiscal", "scenarios", "main_spec"):
    sys.path.insert(0, str(HERE.parent / sub))

import curves

from spec import load_experiment

project = curves.scenarios
cy = curves.climate_years
temperature = load_experiment("drought", "temperature", "drought_temperature")
drought = temperature.drought
RESULTS = temperature.RESULTS
TAS = cy.OUT / "tas_yearly.parquet"
RAIN, T2M, PET = temperature.RAIN, temperature.EXTRA["t2m"], temperature.EXTRA["pet"]
VARIANTS = {"rain_only": RAIN, "rain_t2m": [*RAIN, T2M], "rain_pet": [*RAIN, PET]}
SSPS = (1, 2, 5)
YEARS = list(range(2024, 2056))
NOW = cy.NOW
DRAWS = project.DRAWS


def raw_stats(iso: str, panel: pl.DataFrame) -> dict[str, float]:
    """Within-country mean, sd and linear trend of the raw series on the panel's rows, and evaporative demand on temperature."""
    table = (
        pl.read_parquet(temperature.GLOBAL)
        .select(pl.col("GID_0").alias("ISO"), pl.col("year").cast(pl.Int64), T2M, PET)
        .filter(pl.col("ISO") == iso)
        .join(panel.filter(pl.col("ISO") == iso).select("ISO", "year"), on=["ISO", "year"], how="semi")
        .sort("year")
    )
    year, t, p = (table[c].to_numpy().astype(float) for c in ("year", T2M, PET))
    return {
        "t_sd": float(t.std(ddof=1)),
        "t_trend": float(np.polyfit(year, t, 1)[0]),
        "p_sd": float(p.std(ddof=1)),
        "p_trend": float(np.polyfit(year, p, 1)[0]),
        "p_on_t": float(np.polyfit(t, p, 1)[0]),
    }


def tas_change(table: pl.DataFrame, year: int, ssp: int) -> pl.DataFrame:
    """Per country and model: the change in yearly air temperature (degrees) from the window centred on 2023 to the target's."""
    experiment = cy.SCENARIOS[ssp]
    first, last, _ = cy.window_of(max(year, cy.FIRST_TARGET))
    ahead = cy.window_means(table, experiment, first, last, ["tas_c"])
    now = cy.window_means(table, experiment, NOW - 9, NOW + 10, ["tas_c"]).rename({"tas_c": "tas_now"})
    return ahead.join(now, on=["ISO", "model"]).select("ISO", "model", dT=pl.col("tas_c") - pl.col("tas_now"))


def main(isos: list[str]) -> None:
    panel, _ = temperature.build_panel()
    table = pl.read_parquet(drought.TABLE)
    spreads = (
        table.join(panel.select("ISO", "year"), on=["ISO", "year"], how="semi")
        .group_by("ISO")
        .agg(pl.col("spi3_min_popmean").std().alias("sd3"), pl.col("spi12_min_popmean").std().alias("sd12"))
    )
    stats = {iso: raw_stats(iso, panel) for iso in isos}
    tas = pl.read_parquet(TAS)

    fits = {}
    for name, features in VARIANTS.items():
        with xr.open_datatree(
            temperature.FITS / ("drought_rain.nc" if name == "rain_only" else f"drought_{name}.nc")
        ) as idata:
            kept = project.thin(idata, ["country_effect", "year_effect", "beta"])
        fits[name] = {
            "country": kept["country_effect"],
            "year": kept["year_effect"].sel(year=NOW).to_numpy(),
            "beta": kept["beta"].sel(feature=features).to_numpy(),
        }
    z0 = {iso: panel.filter(pl.col("ISO") == iso).sort("year") for iso in isos}

    def chance(name: str, iso: str, x: np.ndarray) -> np.ndarray:
        f = fits[name]
        linear = (f["country"].sel(ISO=iso).to_numpy() + f["year"])[:, None] + np.einsum("drf,df->dr", x, f["beta"])
        return expit(linear).mean(axis=1)

    rows, inputs = [], []
    # Baselines: weather years moved to the 2023 level of temperature and evaporative demand.
    base_x, baseline = {}, {}
    for iso in isos:
        mine, s = z0[iso], stats[iso]
        shift_years = NOW - mine["year"].to_numpy()
        shifts = {T2M: s["t_trend"] * shift_years / s["t_sd"], PET: s["p_trend"] * shift_years / s["p_sd"]}
        for name, features in VARIANTS.items():
            x = mine.select(features).to_numpy().copy()
            for k, feature in enumerate(features):
                if feature in shifts:
                    x[:, k] += shifts[feature]
            base_x[name, iso] = np.repeat(x[None], DRAWS, axis=0)
            baseline[name, iso] = chance(name, iso, base_x[name, iso])
            record = project.band(baseline[name, iso])
            rows.append(
                {
                    "ISO": iso,
                    "variant": name,
                    "year": NOW,
                    "ssp": 0,
                    **record,
                    "ratio": 1.0,
                    "ratio_lb": 1.0,
                    "ratio_ub": 1.0,
                }
            )

    rng = np.random.default_rng(1)
    for year in YEARS:
        for ssp in SSPS:
            case = cy.case_for(year, ssp)
            change = tas_change(tas, year, ssp)
            both = {m for m in project.usable_models(case["spi"], isos, ["d3", "d12"])} & set(
                project.usable_models(change, isos, ["dT"])
            )
            models = sorted(both)
            picked = [models[i] for i in rng.integers(0, len(models), DRAWS)]
            for iso in isos:
                s, sp = stats[iso], spreads.filter(pl.col("ISO") == iso)
                d3 = project.by_model(case["spi"], iso, "d3", picked) / sp["sd3"][0]
                d12 = project.by_model(case["spi"], iso, "d12", picked) / sp["sd12"][0]
                dT = project.by_model(change, iso, "dT", picked)
                d_t, d_p = dT / s["t_sd"], dT * s["p_on_t"] / s["p_sd"]
                if year in (2030, 2055):
                    inputs.append(
                        {
                            "ISO": iso,
                            "year": year,
                            "ssp": ssp,
                            "models": len(models),
                            "dT_median_degC": float(np.median(dT)),
                            "dT_5": float(np.quantile(dT, 0.05)),
                            "dT_95": float(np.quantile(dT, 0.95)),
                            "dT_in_sd": float(np.median(d_t)),
                            "dPET_in_sd": float(np.median(d_p)),
                            "d12_in_sd": float(np.median(d12)),
                        }
                    )
                for name, features in VARIANTS.items():
                    moves = {RAIN[0]: d3, RAIN[1]: d12, RAIN[2]: d12, T2M: d_t, PET: d_p}
                    x = base_x[name, iso] + np.stack([moves[f] for f in features], axis=1)[:, None, :]
                    draws = chance(name, iso, x)
                    ratio = project.band(draws / baseline[name, iso])
                    record = project.band(draws)
                    rows.append(
                        {
                            "ISO": iso,
                            "variant": name,
                            "year": year,
                            "ssp": ssp,
                            **record,
                            "ratio": ratio["median"],
                            "ratio_lb": ratio["lb"],
                            "ratio_ub": ratio["ub"],
                        }
                    )
        print(year, flush=True)
    pl.DataFrame(rows).write_csv(RESULTS / "projection.csv")
    pl.DataFrame(inputs).write_csv(RESULTS / "inputs.csv")
    final = pl.DataFrame(rows).filter(pl.col("year") == 2055)
    pl.Config.set_tbl_rows(80)
    print(
        final.select("ISO", "variant", "ssp", "median", "ratio", "ratio_lb", "ratio_ub").sort("ISO", "variant", "ssp")
    )
    print(pl.DataFrame(inputs).filter(pl.col("year") == 2055).sort("ISO", "ssp"))


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]])
