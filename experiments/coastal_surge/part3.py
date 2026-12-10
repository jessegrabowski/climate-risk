"""
Task 2026-12-08c, Part 3: do surge terms improve the main specification?

Each of three terms is added, one at a time, to the main specification (``experiments/main_spec/spec.py``: counts of
hydrological disasters and priced hydrological damages, country effects and a shared random-walk year effect), together
with the coastal indicator ``has_lecz`` so that a zero for a landlocked country is not read as a calm year:

    a  surge_max_z            LECZ-population-weighted annual maximum surge, z-scored (own record, then within country)
    b  surge_exposed_share    share of LECZ people whose point's maximum exceeded its own 5-year level
    c  ln_pop_below_water     ln(1 + LECZ people below the year's highest still-water level)

Stages (one fit in memory at a time; fits are cached by ``sample_or_load``):
    counts    full-sample frequency fits; slope, PSIS-LOO gain over the main fit (identical rows), existing slopes
    damage    the same for priced damages (hurdle log-normal)
    forecast  counts, fit 1990-2010, predict 2011-2023 (year effect held at 2010, as the main-spec forecast)
    placebo   geophysical (earthquake etc.) counts with the term
    sens5     counts with the 5 m LECZ versions of the three terms
    coastal   coastal-flood events in EM-DAT by decade
Usage: ``pixi run python experiments/coastal_surge/part3.py <stage> [a b c]``
Results: results/2026-12-08c-coastal-surge/ (CSV files); fitted models data/idata/coastal_surge/ (not in git).
"""

import gc
import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

EXPERIMENTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXPERIMENTS / "main_spec"))
sys.path.insert(0, str(EXPERIMENTS / "hazard_frequency"))

from model import build_hazard_model
from run import SAMPLE_KWARGS, interval
from spec import (
    DAMAGE,
    FREQUENCY,
    WITHIN_COUNTRY,
    build_panel,
    load_experiment,
    raw_hazards,
)
from spec import (
    IDATA as MAIN_IDATA,
)

from climate_risk.models.damage import TARGET as DAMAGE_TARGET
from climate_risk.models.frequency import TARGET
from climate_risk.models.identification import GEOPHYSICAL_COLUMN
from climate_risk.sample import sample_or_load

PROCESSED = Path("data/processed/coastal_surge")
RESULTS = Path("results/2026-12-08c-coastal-surge")
IDATA = Path("data/idata/coastal_surge")
TERMS = {"a": "surge_max_z", "b": "surge_exposed_share", "c": "ln_pop_below_water"}
TERMS_5M = {key: f"{name}_5m" for key, name in TERMS.items()}
INDICATOR = "has_lecz"
CAREFUL = {"damage": {"target_accept": 0.99}}

damage_fit = load_experiment("damage_hazard", "fit", "damage_fit")
main_forecast = load_experiment("main_spec", "forecast", "main_forecast")
earlier = main_forecast.earlier
TRAIN, TEST = main_forecast.TRAIN, main_forecast.TEST


def build_surge_panel() -> pl.DataFrame:
    """The main-specification rows with the surge covariates (zeros and ``has_lecz`` = 0 where landlocked)."""
    panel = build_panel()
    surge = pl.read_parquet(PROCESSED / "surge_covariates_country_year.parquet").select(
        "ISO",
        pl.col("year").cast(pl.Int32),
        "surge_max_z",
        "surge_exposed_share",
        "surge_max_z_5m",
        "surge_exposed_share_5m",
        pl.col(INDICATOR).cast(pl.Float64),
    )
    below = pl.read_parquet(PROCESSED / "surge_pop_below_water_country_year.parquet").select(
        "ISO", pl.col("year").cast(pl.Int32), "ln_pop_below_water", "ln_pop_below_water_5m"
    )
    joined = panel.join(surge, on=["ISO", "year"], how="left", maintain_order="left").join(
        below, on=["ISO", "year"], how="left", maintain_order="left"
    )
    assert joined.height == panel.height
    new = [c for c in joined.columns if c in {*TERMS.values(), *TERMS_5M.values(), INDICATOR}]
    unmatched = joined.filter(pl.col("surge_max_z").is_null()).height
    print(f"{panel.height} rows; {unmatched} without a surge row (set to 0, no coastal zone)", flush=True)
    return joined.with_columns([pl.col(c).fill_null(0.0) for c in new])


def write(rows: list[dict], name: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(RESULTS / name)


def pointwise_loo(path: Path, target: str) -> np.ndarray:
    cache = RESULTS / f"loo_pointwise_{path.stem}.npy"
    if cache.exists():
        return np.load(cache)
    idata = az.from_netcdf(str(path))
    elpd = np.asarray(az.loo(idata, var_name=target, pointwise=True).elpd_i)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.save(cache, elpd)
    del idata
    gc.collect()
    return elpd


def slope_rows(idata, name: str) -> list[dict]:
    rows = []
    posterior = idata["posterior"]
    for term in posterior["feature"].to_numpy():
        draws = posterior["beta"].sel(feature=term).to_numpy().ravel()
        low, high = interval(draws)
        rows.append(
            {
                "model": name,
                "term": str(term),
                "mean": float(draws.mean()),
                "sd": float(draws.std()),
                "lb": low,
                "ub": high,
            }
        )
    return rows


def fit_and_score(
    name: str, model, target: str, path: Path, main_elpd: np.ndarray | None, key: str
) -> tuple[list[dict], dict]:
    print(f"== {name}", flush=True)
    kwargs = {**SAMPLE_KWARGS, **CAREFUL.get(key, {})}
    idata = sample_or_load(str(path), model=model, sample_kwargs=kwargs)
    loo = az.loo(idata, var_name=target, pointwise=True)
    elpd = np.asarray(loo.elpd_i)
    free = [v.name for v in model.free_RVs]
    diag = az.summary(idata, var_names=free, kind="diagnostics")
    score = {
        "model": name,
        "rows": int(elpd.size),
        "elpd": float(loo.elpd),
        "pareto_k_gt_0.7": int((loo.pareto_k > 0.7).sum()),
        "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
        "max_r_hat": float(diag["r_hat"].max()),
        "min_ess_bulk": float(diag["ess_bulk"].min()),
    }
    if main_elpd is not None:
        difference = elpd - main_elpd
        score["loo_gain_over_main"] = float(difference.sum())
        score["loo_gain_se"] = float(np.sqrt(difference.size * difference.var(ddof=1)))
    slopes = slope_rows(idata, name)
    del idata, model
    gc.collect()
    return slopes, score


def stage_full(kind: str, keys: list[str], terms: dict[str, str], tag: str) -> None:
    panel = build_surge_panel()
    if kind == "counts":
        main_elpd = pointwise_loo(MAIN_IDATA / "frequency_main.nc", TARGET)
        base, target = FREQUENCY, TARGET
    else:
        main_elpd = pointwise_loo(MAIN_IDATA / "damage_main.nc", DAMAGE_TARGET)
        base, target = DAMAGE, DAMAGE_TARGET
    slopes_all, scores = [], []
    for key in keys:
        features = [*base, terms[key], INDICATOR]
        name = f"{kind}_{tag}{key}_{terms[key]}"
        assert panel.drop_nulls(features).height == panel.height
        model = (
            build_hazard_model(panel, features)
            if kind == "counts"
            else damage_fit.build_model(panel, features, year_effect=True)
        )
        slopes, score = fit_and_score(name, model, target, IDATA / f"{name}.nc", main_elpd, kind)
        slopes_all += slopes
        scores.append(score)
        write(slopes_all, f"slopes_{kind}{tag}_{'_'.join(keys)}.csv")
        write(scores, f"scores_{kind}{tag}_{'_'.join(keys)}.csv")
        print(score, flush=True)


def stage_placebo(keys: list[str]) -> None:
    panel = build_surge_panel()
    slopes_all, scores = [], []
    main_elpd = pointwise_loo(MAIN_IDATA / "frequency_placebo_main.nc", GEOPHYSICAL_COLUMN)
    for key in keys:
        features = [*FREQUENCY, TERMS[key], INDICATOR]
        name = f"placebo_{key}_{TERMS[key]}"
        model = build_hazard_model(panel, features, target=GEOPHYSICAL_COLUMN)
        slopes, score = fit_and_score(name, model, GEOPHYSICAL_COLUMN, IDATA / f"{name}.nc", main_elpd, "placebo")
        slopes_all += slopes
        scores.append(score)
        write(slopes_all, f"slopes_placebo_{'_'.join(keys)}.csv")
        write(scores, f"scores_placebo_{'_'.join(keys)}.csv")
        print(score, flush=True)


def split_surge() -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Training and held-out rows as the main-spec forecast, plus the surge terms scaled by training years only."""
    panel = (
        build_surge_panel()
        .drop(WITHIN_COUNTRY)
        .join(raw_hazards(), on=["ISO", "year"], how="left", maintain_order="left")
        .with_columns(pl.col(TARGET).fill_null(0))
        .filter(pl.col("year").is_between(TRAIN[0], TEST[1]))
    )
    train = panel.filter(pl.col("year") <= TRAIN[1])
    for column in [
        *WITHIN_COUNTRY,
        TERMS["a"],
    ]:  # the surge z-score was standardised over 1981-2023: redo on training years
        scale = train.group_by("ISO").agg(pl.col(column).mean().alias("mean"), pl.col(column).std().alias("sd"))
        panel = (
            panel.join(scale, on="ISO", how="left", maintain_order="left")
            .with_columns(
                pl.when(pl.col("sd") > 0)
                .then((pl.col(column) - pl.col("mean")) / pl.col("sd"))
                .otherwise(0.0)
                .alias(column)
            )
            .drop("mean", "sd")
        )
    train = panel.filter(pl.col("year") <= TRAIN[1])
    test = panel.filter(pl.col("year") >= TEST[0])
    seen = test.filter(pl.col("ISO").is_in(train["ISO"].unique().implode()))
    return train, seen.sort("ISO", "date"), test.height - seen.height


def stage_forecast(keys: list[str]) -> None:
    train, test, dropped = split_surge()
    observed = test[TARGET].to_numpy().astype(int)
    iso = test["ISO"].to_numpy()
    print({"train": train.height, "test": test.height, "dropped": dropped, "events": int(observed.sum())}, flush=True)

    def pointwise(idata, features: list[str]) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(1)  # the same random-walk increments for every model
        return {
            t: earlier.log_density(observed, *draws)
            for t, draws in earlier.held_out_draws(idata, train, test, features, rng).items()
        }

    main_idata = sample_or_load(
        str(MAIN_IDATA / "forecast_main.nc"), model=build_hazard_model(train, FREQUENCY), sample_kwargs=SAMPLE_KWARGS
    )
    assert np.array_equal(main_idata["observed_data"][TARGET].to_numpy(), train[TARGET].to_numpy())
    main_density = pointwise(main_idata, FREQUENCY)
    del main_idata
    gc.collect()
    rows = []
    for key in keys:
        features = [*FREQUENCY, TERMS[key], INDICATOR]
        name = f"forecast_{key}_{TERMS[key]}"
        print(f"== {name}", flush=True)
        idata = sample_or_load(
            str(IDATA / f"{name}.nc"), model=build_hazard_model(train, features), sample_kwargs=SAMPLE_KWARGS
        )
        assert np.array_equal(idata["observed_data"][TARGET].to_numpy(), train[TARGET].to_numpy())
        diverging = int(np.asarray(idata["sample_stats"]["diverging"].values).sum())
        density = pointwise(idata, features)
        for treatment in density:
            difference = density[treatment] - main_density[treatment]
            rows.append(
                {
                    "term": TERMS[key],
                    "year_effect": treatment,
                    "test_rows": int(observed.size),
                    "log_density": float(density[treatment].sum()),
                    "gain_over_main": float(difference.sum()),
                    "se_countries": earlier.clustered_se(difference, iso),
                    "divergences": diverging,
                }
            )
        del idata
        gc.collect()
        write(rows, f"forecast_scores_{'_'.join(keys)}.csv")
        print(rows[-2:], flush=True)


def stage_coastal() -> None:
    """Coastal-flood events in EM-DAT by decade (flood subtype), beside storms and all floods."""
    import pandas as pd

    from climate_risk.data_functions.emdat_processing import load_emdat_events

    events = load_emdat_events(Path("data"))
    frame = events.to_pandas() if hasattr(events, "to_pandas") else pd.DataFrame(events)
    print(frame.columns.tolist(), flush=True)
    sub = next(c for c in frame.columns if "ubtype" in c and "isaster" in c)
    kind = next(c for c in frame.columns if c.lower() in {"disaster type", "disaster_type"})
    frame = frame.assign(year=pd.to_datetime(frame["date"]).dt.year)
    year = "year"
    coastal = frame[frame[sub].astype(str).str.contains("oastal", case=False, na=False)]
    decade = (coastal[year] // 10 * 10).value_counts().sort_index()
    table = pd.DataFrame({"decade": decade.index, "coastal_flood_events": decade.values})
    floods = frame[frame[kind] == "Flood"]
    storms = frame[frame[kind] == "Storm"]
    for label, part in (("all_floods", floods), ("all_storms", storms)):
        d = (part[year] // 10 * 10).value_counts().sort_index()
        table = table.merge(pd.DataFrame({"decade": d.index, label: d.values}), how="outer", on="decade")
    table = table.sort_values("decade").fillna(0)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "coastal_flood_by_decade.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    stage, keys = sys.argv[1], sys.argv[2:] or ["a", "b", "c"]
    IDATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if stage == "counts":
        stage_full("counts", keys, TERMS, "")
    elif stage == "damage":
        stage_full("damage", keys, TERMS, "")
    elif stage == "sens5":
        stage_full("counts", keys, TERMS_5M, "5m_")
    elif stage == "placebo":
        stage_placebo(keys)
    elif stage == "forecast":
        stage_forecast(keys)
    elif stage == "coastal":
        stage_coastal()
    else:
        raise SystemExit(f"unknown stage {stage}")
