"""
Drought occurrence for the artifact: one forecast of the chance that EM-DAT records a drought starting, per country and year.

The global occurrence model of ``drought/temperature.py`` with every input that can be projected: the lowest SPI-3 and
SPI-12 of the year, last year's lowest SPI-12 and the country's yearly air temperature (each z-scored within country),
country effects and a shared year effect. Soil moisture and evaporative demand are left out (no usable projection).

Past: the model's chance in each year 1981-2023 given that year's own weather and recording effect, against whether EM-DAT
recorded a start. Future: the observed 1981-2023 weather years, with temperature moved to the 2023 level along the
country's own trend (so 1981 is not a cooler "today"), then moved by one CMIP6 model's change (delta method) in the lowest
SPI and in air temperature to each year's climate, recording held at 2023, pooled over weather years and posterior draws.
Lower / central / higher = SSP1 / SSP2 / SSP5 climate. No economic inputs. Occurrence only.

Adds a ``drought`` key to ``results/2026-12-08-artifact/data/<iso>.json`` (``export_json.py ISO`` first). Contains
EM-DAT-derived recorded values: private use only.

Usage: ``pixi run python experiments/multi/drought_export.py ISO [ISO ...]``
"""

import json
import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit

HERE = Path(__file__).resolve().parent
for sub in ("fiscal", "scenarios", "main_spec", "drought"):
    sys.path.insert(0, str(HERE.parent / sub))

import curves

from spec import load_experiment

project = curves.scenarios
cy = curves.climate_years
projection = load_experiment("drought", "project_temperature", "drought_project_temperature")
temperature = projection.temperature
OUT = Path("results/2026-12-08-artifact/data")
SSPS = (1, 2, 5)
YEARS = list(range(2023, 2056))
NOW = cy.NOW
FEATURES = [*temperature.RAIN, temperature.EXTRA["t2m"]]
DRAWS = project.DRAWS
SD_FLAG = 2.0  # projected temperature this many sd above the 2023 level is beyond most fitted years
QUANTILES = (("q5", 0.055), ("q25", 0.25), ("q50", 0.5), ("q75", 0.75), ("q95", 0.945))


def r(x: float, digits: int = 4) -> float:
    return float(np.round(x, digits)) if np.isfinite(x) else 0.0


def global_effects(panel: pl.DataFrame, kept: dict) -> dict[str, float]:
    """Across all countries: chance ratio for this year's SPI-3 and SPI-12 1 sd drier, and for temperature 1 sd higher."""
    beta = kept["beta"].sel(feature=FEATURES).to_numpy()
    country = kept["country_effect"]
    names = [str(i) for i in country["ISO"].to_numpy()]
    idx = np.array([names.index(i) for i in panel["ISO"].to_list()])
    years = kept["year_effect"]["year"].to_numpy()
    yidx = panel["year"].to_numpy() - int(years[0])
    x = panel.select(FEATURES).to_numpy()
    linear = country.to_numpy()[:, idx] + kept["year_effect"].to_numpy()[:, yidx] + beta @ x.T
    base = linear - beta @ x.T
    usual = expit(base).mean(axis=1)
    out = {}
    for key, shift in (("rain_dry_1sd", -(beta[:, 0] + beta[:, 1])), ("temperature_1sd", beta[:, 3])):
        draws = expit(base + shift[:, None]).mean(axis=1) / usual
        band = project.band(draws)
        out[key], out[f"{key}_lb"], out[f"{key}_ub"] = r(band["median"], 2), r(band["lb"], 2), r(band["ub"], 2)
    return out


def main(isos: list[str]) -> None:
    panel, _ = temperature.build_panel()
    missing = [i for i in isos if i not in set(panel["ISO"].unique())]
    if missing:
        raise SystemExit(f"no drought panel rows for {missing}")
    with xr.open_datatree(temperature.FITS / "drought_rain_t2m.nc") as idata:
        kept = project.thin(idata, ["country_effect", "year_effect", "beta"])
    beta = kept["beta"].sel(feature=FEATURES).to_numpy()
    table = pl.read_parquet(temperature.drought.TABLE)
    spreads = (
        table.join(panel.select("ISO", "year"), on=["ISO", "year"], how="semi")
        .group_by("ISO")
        .agg(pl.col("spi3_min_popmean").std().alias("sd3"), pl.col("spi12_min_popmean").std().alias("sd12"))
    )
    stats = {iso: projection.raw_stats(iso, panel) for iso in isos}
    tas = pl.read_parquet(projection.TAS)
    low = panel.select(FEATURES).to_numpy().min(axis=0)
    glob = global_effects(panel, kept)
    now_effect = kept["year_effect"].sel(year=NOW).to_numpy()

    def chance(iso: str, x: np.ndarray, effect: np.ndarray) -> np.ndarray:
        linear = (kept["country_effect"].sel(ISO=iso).to_numpy()[:, None] + effect) + np.einsum("drf,df->dr", x, beta)
        return expit(linear)

    # Climate cases once for all countries: the same climate model is paired with the same draw for every country.
    cases = {(y, k): cy.case_for(y, k) for y in YEARS[1:] for k in SSPS}
    changes = {(y, k): projection.tas_change(tas, y, k) for y in YEARS[1:] for k in SSPS}
    rng = np.random.default_rng(1)
    picks = {}
    for key in cases:
        both = set(project.usable_models(cases[key]["spi"], isos, ["d3", "d12"])) & set(
            project.usable_models(changes[key], isos, ["dT"])
        )
        models = sorted(both)
        picks[key] = ([models[i] for i in rng.integers(0, len(models), DRAWS)], len(models))

    for iso in isos:
        mine = panel.filter(pl.col("ISO") == iso).sort("year")
        s = stats[iso]
        sd3, sd12 = spreads.filter(pl.col("ISO") == iso).row(0)[1:]
        x0 = mine.select(FEATURES).to_numpy()

        # Past: each year's own weather and year effect.
        years = mine["year"].to_list()
        ye = np.stack([kept["year_effect"].sel(year=y).to_numpy() for y in years], axis=1)
        p_past = expit(kept["country_effect"].sel(ISO=iso).to_numpy()[:, None] + ye + np.einsum("rf,df->dr", x0, beta))
        recorded = mine["drought"].to_numpy().astype(int)
        t = project.band(p_past.sum(axis=1))
        past = {"year": years, "recorded": recorded.tolist()}
        for name, q in (
            ("q5", 0.055),
            ("q12", 0.125),
            ("q25", 0.25),
            ("q50", 0.5),
            ("q75", 0.75),
            ("q87", 0.875),
            ("q95", 0.945),
        ):
            past[name] = [r(v) for v in np.quantile(p_past, q, axis=0)]
        past["mean"] = [r(v) for v in p_past.mean(axis=0)]
        fit = {
            "years": len(years),
            "years_with_record": int(recorded.sum()),
            "predicted_total": r(t["median"], 2),
            "predicted_lb": r(t["lb"], 2),
            "predicted_ub": r(t["ub"], 2),
            "mean_chance_record_years": r(float(p_past[:, recorded == 1].mean()) if recorded.any() else 0.0),
            "mean_chance_other_years": r(float(p_past[:, recorded == 0].mean())),
        }

        # Baseline: weather years with temperature moved to its 2023 level along the country's trend.
        x_base = np.repeat(x0[None], DRAWS, axis=0).copy()
        x_base[:, :, 3] += (s["t_trend"] * (NOW - mine["year"].to_numpy()) / s["t_sd"])[None, :]
        baseline = chance(iso, x_base, now_effect[:, None]).mean(axis=1)
        names = ("year", "q5", "q25", "q50", "q75", "q95", "mean", "ratio", "ratio_lb", "ratio_ub")
        future = {"0": {n: [] for n in names}}
        future["0"]["year"] = [NOW]
        for n, q in QUANTILES:
            future["0"][n] = [r(float(np.quantile(baseline, q)))]
        future["0"]["mean"] = [r(float(baseline.mean()))]
        for n in ("ratio", "ratio_lb", "ratio_ub"):
            future["0"][n] = [1.0]
        inputs, worst = {}, 0.0
        for k in SSPS:
            f = {n: list(future["0"][n]) for n in names}
            for y in YEARS[1:]:
                picked, count = picks[y, k]
                d3 = project.by_model(cases[y, k]["spi"], iso, "d3", picked) / sd3
                d12 = project.by_model(cases[y, k]["spi"], iso, "d12", picked) / sd12
                dT = project.by_model(changes[y, k], iso, "dT", picked) / s["t_sd"]
                x = x_base + np.stack([d3, d12, d12, dT], axis=1)[:, None, :]
                draws = chance(iso, x, now_effect[:, None]).mean(axis=1)
                b = project.band(draws / baseline)
                f["year"].append(y)
                for n, q in QUANTILES:
                    f[n].append(r(float(np.quantile(draws, q))))
                f["mean"].append(r(float(draws.mean())))
                f["ratio"].append(r(b["median"], 3))
                f["ratio_lb"].append(r(b["lb"], 3))
                f["ratio_ub"].append(r(b["ub"], 3))
                if y == 2055:
                    inputs[str(k)] = {
                        "models": count,
                        "warming_degC": r(float(np.median(dT * s["t_sd"])), 2),
                        "warming_sd": r(float(np.median(dT)), 2),
                        "below_range": r(float((x < low).any(axis=2).mean()), 3),
                    }
                    worst = max(worst, float(np.median(dT)))
            future[str(k)] = f

        flags = []
        if fit["years_with_record"] == 0:
            flags.append(
                "EM-DAT has no drought start recorded for this country in 1981–2023, so the model's level cannot be checked against a record."
            )
        elif fit["years_with_record"] < 5:
            flags.append(
                f"EM-DAT records a drought start in only {fit['years_with_record']} of {fit['years']} years: the check against the record is thin."
            )
        if not fit["predicted_lb"] <= fit["years_with_record"] <= fit["predicted_ub"]:
            flags.append(
                f"The record ({fit['years_with_record']} years) lies outside the model's 89% range for the total ({fit['predicted_lb']:.1f}–{fit['predicted_ub']:.1f})."
            )
        flags.append(
            "Temperature adds only a little to how well the model predicts past records. Its effect comes from comparing hot and cooler years, and part of that is hot years also being dry years."
        )
        if worst >= SD_FLAG:
            central = inputs["2"]["warming_sd"]
            flags.append(
                f"By 2055 temperature is {central:.1f} standard deviations above the 2023 level in the central case and up to {worst:.1f} in the higher case, beyond most years the model was fitted on, so the later years and the higher case are the least certain."
            )

        path = OUT / f"{iso.lower()}.json"
        data = json.loads(path.read_text())
        data["drought"] = {"past": past, "fit": fit, "future": future, "inputs": inputs, "flags": flags, "global": glob}
        path.write_text(json.dumps(data, separators=(",", ":")))
        print(
            iso,
            f"record {fit['years_with_record']}/{fit['years']}, predicted {fit['predicted_total']} ({fit['predicted_lb']}-{fit['predicted_ub']});",
            f"today {future['0']['q50'][0]:.3f}; 2055 ratio",
            {
                k: (future[str(k)]["ratio"][-1], future[str(k)]["ratio_lb"][-1], future[str(k)]["ratio_ub"][-1])
                for k in SSPS
            },
            inputs["2"],
            flags[:-1] if len(flags) > 1 else [],
            flush=True,
        )
    print(glob)


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]])
