"""
Queue Q6: projected event counts, priced losses and drought starts under warming, from the main specification.

Baseline: each country's weather of 1981-2023 as observed, with population, income and the year effect (recording) at
their 2023 values. A case shifts that weather and nothing else:

    rx5day        by one CMIP6 model's change in standard-deviation units (SSP windows: the model's own run; warming
                  levels: the model's change per degree times the degrees above 1995-2014)
    storm rain    millimetres times (1 + the same model's relative change in rx5day)
    cyclone share times CLIMADA's Knutson 2020 storm-frequency effect (median; 5th and 95th percentile as variants)
    river flow    held as observed; variant "flow_follows_rain" moves it with rx5day along the observed relation
    drought       lowest SPI-3 and SPI-12 by the same CMIP6 model's change (SSP) or change per degree (levels)

Each posterior draw is paired with one climate model, the same one for every country, so regional totals add up.

Needs: main_spec/fits.py, main_spec/unpriced.py, scenarios/pr_spi.py and drought_rain.py.
Usage: ``pixi run python experiments/scenarios/project.py [--tail]``

``--tail`` takes the size of a loss from the skewed, size-dependent model of ``main_spec/size_tail.py`` instead of the
one-spread log-normal, and writes to the large-losses folder.
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))

from spec import DAMAGE, FLOW, FREQUENCY, IDATA, RAIN, TC, TC_RAIN, build_panel, load_experiment, raw_hazards

from climate_risk.models.damage import MIN_MU
from climate_risk.models.frequency import MAX_MU
from climate_risk.models.frequency import MIN_MU as MIN_RATE

unpriced = load_experiment("main_spec", "unpriced", "unpriced")
emulator = load_experiment("emulator", "emulator", "emulator")
drought = load_experiment("scenarios", "drought_rain", "drought_rain")
tail = load_experiment("main_spec", "size_tail", "size_tail")
effects = load_experiment("main_spec", "tail_effects", "tail_effects")

RESULTS = Path("results/2026-11-30-scenarios")
DELTAS = Path("results/2026-11-24-cmip6-rx5day/country_deltas.parquet")
EMULATOR = Path("results/2026-11-27b-emulator")
SPI = Path("data/processed/scenarios/cmip6_spi.parquet")
CASE_COUNTRIES = ["LAO", "NPL", "CRI", "BFA", "ZMB", "MAR"]
SEA = ["MMR", "THA", "LAO", "KHM", "VNM", "IDN", "MYS", "PHL", "TLS"]
LEVELS = (1.5, 2.0, 3.0, 4.0)
LOSS_VERSIONS = ("a", "b", "d")  # which chance-of-a-loss model; the size model is the same
DRAWS = 1000
YEARS_PER_DRAW = 200  # simulated years behind the return-period losses
NOW = 2023
FIRST = 1981  # first weather year
WEATHER = {RAIN, TC, TC_RAIN, FLOW}  # covariates that follow the observed year; others are held at 2023


def adjust_observed(iso: str, years: np.ndarray, columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Hook for experiments: the observed columns of a country after the controls are fixed at 2023 (default: as is)."""
    return columns


def thin(idata, names: list[str]) -> dict[str, np.ndarray]:
    posterior = idata["posterior"].to_dataset()[names].stack(s=("chain", "draw"))
    posterior = posterior.isel(s=np.linspace(0, posterior.sizes["s"] - 1, DRAWS).astype(int)).transpose("s", ...)
    return {name: posterior[name].load() for name in names}


class Linear:
    """The linear predictor of one fitted model for a country's rows, at the year effect of ``year`` (2023)."""

    def __init__(
        self, path: Path, panel: pl.DataFrame, features: list[str], extra: tuple[str, ...] = (), year: int = NOW
    ) -> None:
        with xr.open_datatree(path) as idata:
            kept = thin(idata, ["country_effect", "beta", "year_effect", *extra])
        self.features = features
        self.beta = kept["beta"].sel(feature=features).to_numpy()
        self.country = kept["country_effect"]
        self.year = kept["year_effect"].sel(year=year).to_numpy()
        self.extra = {name: kept[name].to_numpy() for name in extra}
        values = panel.select(features).to_numpy()
        # The standardisation used in fitting: over the rows of the main specification.
        self.mean, self.sd = values.mean(axis=0), values.std(axis=0)
        self.values = values

    def __call__(self, iso: str, columns: dict[str, np.ndarray]) -> np.ndarray:
        """``columns`` holds each feature as rows or draws x rows; returns draws x rows."""
        shape = np.broadcast_shapes(*[v.shape for v in columns.values()], (DRAWS, 1))
        out = np.zeros(shape) + (self.country.sel(ISO=iso).to_numpy() + self.year)[:, None]
        for k, feature in enumerate(self.features):
            out += self.beta[:, [k]] * ((columns[feature] - self.mean[k]) / self.sd[k])
        return out


def check_standardisation(linear: Linear, panel: pl.DataFrame) -> None:
    """The scaling above must be the library's, as used in the fits."""
    _, scaled = unpriced.standardize(panel.to_pandas(), linear.features)
    mine = (linear.values - linear.mean) / linear.sd
    assert np.allclose(mine, scaled[[f"{f}__standardized" for f in linear.features]].to_numpy())


class LossSize:
    """The size of a loss under either size model: its mean, and draws of it from fixed random numbers."""

    def __init__(self, panel: pl.DataFrame, *, skewed_by_size: bool) -> None:
        self.skewed_by_size = skewed_by_size
        path = IDATA / (f"size_{effects.CHOSEN}_all.nc" if skewed_by_size else "damage_main.nc")
        extra = ("sigma", "spread_slope", "skew") if skewed_by_size else ("sigma",)
        self.linear = Linear(path, panel, DAMAGE, extra)

    def __call__(self, iso: str, columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Location, spread and skew of ln(loss), as draws x rows (or broadcastable to it)."""
        mu = np.maximum(np.logaddexp(0.0, self.linear(iso, columns)), MIN_MU)
        spread = self.linear.extra["sigma"][:, None]
        alpha = np.zeros((DRAWS, 1))
        if self.skewed_by_size:
            slope = self.linear.extra["spread_slope"][:, None]
            spread = spread * np.exp(slope * (np.clip(mu, *tail.SPAN) - tail.CENTRE))
            alpha = self.linear.extra["skew"][:, None]
        return {"mu": mu, "spread": spread, "alpha": alpha}


def return_rows(case: str, iso: str, variant: str, version: str, loss: np.ndarray) -> list[dict]:
    """Yearly loss exceeded once in 4, 10, 50 and 100 simulated years, pooled over draws."""
    return [
        {
            "case": case,
            "ISO": iso,
            "variant": variant,
            "quantity": f"loss_{version}_{period}yr_musd",
            "median": float(np.quantile(loss, 1 - 1 / period)),
        }
        for period in (4, 10, 50, 100)
    ]


def climate_cases(levels: tuple[float, ...] = LEVELS) -> list[dict]:
    """Every case: its name, its storm warming, and per climate quantity a table of (ISO, model, change)."""
    deltas = pl.read_parquet(DELTAS).with_columns(pl.col("model").str.to_lowercase().str.replace_all("-", "_"))
    warming = pl.read_csv(EMULATOR / "warming_by_model.csv")
    medians = pl.read_csv(EMULATOR / "warming_by_scenario.csv")
    base = pl.read_csv(EMULATOR / "baselines.csv")
    reference, storm_base = base["warming_1995_2014"][0], base["warming_storm_years_1981_2025"][0]

    spi = pl.read_parquet(SPI)
    history = spi.filter(pl.col("scenario") == "historical").drop("scenario", "window")
    cds = {"ssp1_2_6": "ssp126", "ssp2_4_5": "ssp245", "ssp3_7_0": "ssp370", "ssp5_8_5": "ssp585"}
    spi = (
        spi.filter(pl.col("scenario") != "historical")
        .with_columns(pl.col("scenario").replace_strict(cds))
        .join(history, on=["ISO", "model"], suffix="_then")
        .select(
            "ISO",
            "model",
            "scenario",
            "window",
            d3=pl.col("spi3_min") - pl.col("spi3_min_then"),
            d12=pl.col("spi12_min") - pl.col("spi12_min_then"),
        )
    )

    def per_degree(table: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
        joined = table.join(
            warming.select("model", "scenario", "window", "warming"), on=["model", "scenario", "window"]
        )
        joined = joined.drop_nulls(columns).filter(pl.all_horizontal(pl.col(columns).is_not_nan()))
        return joined.group_by("ISO", "model").agg(
            [((pl.col("warming") * pl.col(c)).sum() / (pl.col("warming") ** 2).sum()).alias(c) for c in columns]
        )

    rain_slope = per_degree(deltas, ["dz", "rel_change_mean"])
    spi_slope = per_degree(spi, ["d3", "d12"])
    cases = []
    for level in levels:
        step = level - reference
        cases.append(
            {
                "case": f"{level} C",
                "warming": level,
                "storm_warming": level - storm_base,
                "rain": rain_slope.with_columns(pl.col("dz", "rel_change_mean") * step),
                "spi": spi_slope.with_columns(pl.col("d3", "d12") * step),
            }
        )
    for row in medians.sort("scenario", "window").iter_rows(named=True):
        mine = (pl.col("scenario") == row["scenario"]) & (pl.col("window") == row["window"])
        cases.append(
            {
                "case": f"{row['scenario']} {row['window']}",
                "warming": row["above_1850_1900"],
                "storm_warming": row["above_1850_1900"] - storm_base,
                "rain": deltas.filter(mine).select("ISO", "model", "dz", "rel_change_mean"),
                "spi": spi.filter(mine).select("ISO", "model", "d3", "d12"),
            }
        )
    return cases


def by_model(table: pl.DataFrame, iso: str, column: str, models: list[str]) -> np.ndarray:
    """The country's change for each model in ``models``; a model without a value is an error."""
    lookup = dict(table.filter(pl.col("ISO") == iso).select("model", column).iter_rows())
    values = np.array([lookup.get(m, np.nan) for m in models], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{iso} {column}: no value for {sorted(set(np.array(models)[~np.isfinite(values)]))}")
    return values


def usable_models(table: pl.DataFrame, countries: list[str], columns: list[str]) -> list[str]:
    """Models that have every column for every country."""
    good = table.filter(
        pl.col("ISO").is_in(countries),
        pl.all_horizontal(pl.col(columns).is_not_null() & pl.col(columns).is_not_nan()),
    )
    counts = good.group_by("model").len().filter(pl.col("len") == len(countries))
    return sorted(counts["model"].to_list())


def band(values: np.ndarray) -> dict[str, float]:
    low, high = unpriced.interval(values)
    return {"median": float(np.median(values)), "lb": low, "ub": high}


def simulate_years(rng: np.random.Generator, p: np.ndarray, size: dict[str, np.ndarray], row: np.ndarray, skewed: bool):
    """Yearly priced losses (million US$), draws x years: ``row`` picks the weather year behind each simulated one."""
    mu = size["mu"]
    hit = rng.random(row.shape) < np.take_along_axis(p, row, axis=1)
    z = rng.standard_normal(row.shape)
    if skewed:  # skew-normal from two normals; the one-spread model uses the first alone
        delta = size["alpha"] / np.sqrt(1 + size["alpha"] ** 2)
        z = delta * np.abs(z) + np.sqrt(1 - delta**2) * rng.standard_normal(row.shape)
    spread = np.take_along_axis(np.broadcast_to(size["spread"], mu.shape), row, axis=1)
    return hit * np.exp(np.take_along_axis(mu, row, axis=1) + spread * z) / 1000


def region_rows(years: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    The row of one region member behind each simulated year, so that all members see the same weather year.

    ``years`` are the member's years in row order. Where it has no row for the shared year, one of its own is drawn.
    """
    shared = np.random.default_rng(3).integers(FIRST, NOW + 1, (DRAWS, YEARS_PER_DRAW))
    position = np.full(NOW - FIRST + 1, -1)
    position[years - FIRST] = np.arange(len(years))
    row = position[shared - FIRST]
    return np.where(row >= 0, row, rng.integers(0, len(years), row.shape))


def shift_weather(
    case: dict, iso: str, observed: dict, picked: list[str], ratios: dict, variant: str, follow: float
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, float]:
    """
    The country's observed weather moved to a case, one climate model per draw.

    Returns the shifted columns, the rx5day change (standard-deviation units and relative, draws x 1) and the factor on
    cyclone exposure.
    """
    columns = dict(observed)
    dz = by_model(case["rain"], iso, "dz", picked)[:, None]
    relative = by_model(case["rain"], iso, "rel_change_mean", picked)[:, None]
    ratio = ratios["p05" if variant == "storm_p05" else "p95" if variant == "storm_p95" else "median"]
    factor = float(ratio.get(iso, 1.0))
    storm_mm = np.expm1(observed[TC_RAIN]) * 100
    columns[RAIN] = observed[RAIN] + dz
    columns[TC] = np.minimum(observed[TC] * factor, 1.0)
    columns[TC_RAIN] = np.log1p(storm_mm * np.maximum(1 + relative, 0.0) / 100)
    if variant == "flow_follows_rain":
        columns[FLOW] = observed[FLOW] + follow * dz
    return columns, dz, relative, factor


def project(
    results: Path,
    *,
    skewed: bool,
    report: list[str] | None = None,
    return_periods: list[str] | None = None,
    region_return_periods: bool = False,
) -> None:
    """
    Write the projection tables to ``results``.

    ``report`` limits the countries computed (default: case countries and Southeast Asia). Climate models are always
    paired over that default set plus ``report``, so a single country gets the same pairing as in the full run.
    Southeast Asia totals are written only when all its members are computed. ``return_periods`` lists the countries
    with simulated return-period losses (default: the case countries).
    """
    results.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    panel = panel.join(raw_hazards().rename({RAIN: "rain_mm_raw", FLOW: "flow_raw"}), on=["ISO", "year"], how="left")
    known = set(panel["ISO"].unique())
    pool = sorted(set(CASE_COUNTRIES) | set(SEA) & known | set(report or []))
    countries = pool if report is None else sorted(report)
    return_periods = CASE_COUNTRIES if return_periods is None else return_periods
    whole_sea = set(SEA) & known <= set(countries)
    region: dict[tuple, np.ndarray] = {}
    missing = sorted(set(SEA) - set(panel["ISO"].unique()))
    # How river flow moved with rain within countries, for the variant.
    follow = float(np.polyfit(panel[RAIN].to_numpy(), panel[FLOW].to_numpy(), 1)[0])

    frequency = Linear(IDATA / "frequency_main.nc", panel, FREQUENCY, ("psi",))
    size = LossSize(panel, skewed_by_size=skewed)
    check_standardisation(frequency, panel)
    check_standardisation(size.linear, panel)
    priced = unpriced.flags(panel)["priced"].to_numpy()
    constant = unpriced.constant_chance(int(priced.sum()), panel.height, DRAWS)
    chances = {v: Linear(IDATA / f"all_occurrence_{v}.nc", panel, DAMAGE) for v in LOSS_VERSIONS if v != "a"}

    storms = emulator.Storms()
    cases = [{"case": "baseline 2023", "warming": None, "storm_warming": None}, *climate_cases()]
    drought_panel, _ = drought.drought.build_panel()
    with xr.open_datatree(drought.FIT) as idata:
        dry = thin(idata, ["country_effect", "year_effect", "beta"])
    table = pl.read_parquet(drought.drought.TABLE)
    spreads = (
        table.join(drought_panel.select("ISO", "year"), on=["ISO", "year"], how="semi")
        .group_by("ISO")
        .agg(pl.col("spi3_min_popmean").std().alias("sd3"), pl.col("spi12_min_popmean").std().alias("sd12"))
    )

    rows: list[dict] = []
    flags: list[dict] = []
    inputs: list[dict] = []
    totals: dict[tuple, np.ndarray] = {}
    baseline: dict[tuple, np.ndarray] = {}
    variants = ("central", "flow_follows_rain", "storm_p05", "storm_p95")
    for number, case in enumerate(cases):
        base = number == 0
        rng = np.random.default_rng(1)
        if not base:
            rain_models = usable_models(case["rain"], pool, ["dz", "rel_change_mean"])
            picked = [rain_models[i] for i in rng.integers(0, len(rain_models), DRAWS)]
            ratios = {
                name: storms.ratios(case["storm_warming"], index)
                for name, index in (("median", 2), ("p05", 0), ("p95", 4))
            }
        for iso in countries:
            mine = panel.filter(pl.col("ISO") == iso).sort("year")
            now = mine.filter(pl.col("year") == NOW)
            assert now.height == 1, f"{iso} has no {NOW} row"
            observed = {f: mine[f].to_numpy() for f in {*FREQUENCY, *DAMAGE}}
            for control in set(FREQUENCY + DAMAGE) - WEATHER:
                observed[control] = np.full(mine.height, now[control][0])
            observed = adjust_observed(iso, mine["year"].to_numpy(), observed)
            for variant in ("central",) if base else variants:
                columns = dict(observed)
                if not base:
                    columns, dz, relative, factor = shift_weather(case, iso, observed, picked, ratios, variant, follow)
                    if variant == "central":
                        inputs.append(
                            {
                                "case": case["case"],
                                "ISO": iso,
                                "models": len(rain_models),
                                "rx5day_change_sd_units": float(np.median(dz)),
                                "rx5day_change_percent": float(np.median(relative) * 100),
                                "cyclone_share_factor": factor,
                            }
                        )
                    if variant in ("central", "flow_follows_rain"):
                        share = {
                            f"{name}_beyond_panel": float((columns[f] > panel[f].max()).mean())
                            for name, f in (("rain", RAIN), ("storm_rain", TC_RAIN), ("cyclone", TC), ("flow", FLOW))
                        }
                        flags.append(
                            {
                                "case": case["case"],
                                "ISO": iso,
                                "variant": variant,
                                **share,
                                "rain_below_panel": float((columns[RAIN] < panel[RAIN].min()).mean()),
                                "rain_beyond_own_record": float((columns[RAIN] > observed[RAIN].max()).mean()),
                            }
                        )
                linear = frequency(iso, columns)
                rate = np.clip(np.logaddexp(0.0, linear), MIN_RATE, MAX_MU)
                values = {"events": (frequency.extra["psi"][:, None] * rate).mean(axis=1)}
                loss_size = size(iso, columns)
                mu = loss_size["mu"]
                mean_size = tail.expected_size(loss_size)
                for version in LOSS_VERSIONS:
                    if version == "a":
                        p = np.broadcast_to(constant[:, None], mu.shape)
                    else:
                        p = expit(chances[version](iso, columns))
                    values[f"loss_{version}_musd"] = (p * mean_size).mean(axis=1) / 1000
                    if iso in return_periods and variant == "central":
                        # Simulated yearly totals, with the same random numbers in every case.
                        draw = np.random.default_rng(2)
                        row = draw.integers(0, mine.height, (DRAWS, YEARS_PER_DRAW))
                        loss = simulate_years(draw, p, loss_size, row, skewed)
                        rows += return_rows(case["case"], iso, variant, version, loss)
                    if region_return_periods and iso in SEA and variant == "central":
                        # Own random numbers per member (the same in every case); only the weather year is shared.
                        draw = np.random.default_rng([4, SEA.index(iso)])
                        row = region_rows(mine["year"].to_numpy(), draw)
                        loss = simulate_years(draw, p, loss_size, row, skewed)
                        region[case["case"], version] = region.get((case["case"], version), 0) + loss
                for quantity, draws in values.items():
                    key = (iso, variant, quantity)
                    if base:
                        for v in variants:
                            baseline[iso, v, quantity] = draws
                    record = {"case": case["case"], "ISO": iso, "variant": variant, "quantity": quantity, **band(draws)}
                    if not base:
                        change = band(draws / baseline[key])
                        record |= {"ratio": change["median"], "ratio_lb": change["lb"], "ratio_ub": change["ub"]}
                    rows.append(record)
                    if iso in SEA and whole_sea:
                        total = (case["case"], variant, quantity)
                        totals[total] = totals.get(total, 0) + draws
        # Drought: its own climate models (those with monthly rain).
        if not base:
            have = [c for c in pool if c in set(drought_panel["ISO"].unique())]
            spi_models = usable_models(case["spi"], have, ["d3", "d12"])
            spi_picked = [spi_models[i] for i in rng.integers(0, len(spi_models), DRAWS)]
        for iso in countries:
            mine = drought_panel.filter(pl.col("ISO") == iso).sort("year")
            if mine.is_empty():
                continue
            x = np.repeat(mine.select(drought.FEATURES).to_numpy()[None, :, :], DRAWS, axis=0)
            below = None
            if not base:
                spread = spreads.filter(pl.col("ISO") == iso)
                d3 = by_model(case["spi"], iso, "d3", spi_picked) / spread["sd3"][0]
                d12 = by_model(case["spi"], iso, "d12", spi_picked) / spread["sd12"][0]
                x = x + np.stack([d3, d12, d12], axis=1)[:, None, :]
                low = drought_panel.select(drought.FEATURES).to_numpy().min(axis=0)
                below = float((x < low).any(axis=2).mean())
                inputs.append(
                    {
                        "case": case["case"],
                        "ISO": iso,
                        "models_drought": len(spi_models),
                        "spi3_change_sd_units": float(np.median(d3)),
                        "spi12_change_sd_units": float(np.median(d12)),
                        "drought_inputs_below_panel": below,
                    }
                )
            linear = (dry["country_effect"].sel(ISO=iso).to_numpy() + dry["year_effect"].sel(year=NOW).to_numpy())[
                :, None
            ] + np.einsum("drf,df->dr", x, dry["beta"].sel(feature=drought.FEATURES).to_numpy())
            draws = expit(linear).mean(axis=1)
            if base:
                baseline[iso, "central", "drought_start_chance"] = draws
            record = {
                "case": case["case"],
                "ISO": iso,
                "variant": "central",
                "quantity": "drought_start_chance",
                **band(draws),
            }
            if not base:
                change = band(draws / baseline[iso, "central", "drought_start_chance"])
                record |= {"ratio": change["median"], "ratio_lb": change["lb"], "ratio_ub": change["ub"]}
            rows.append(record)
            if iso in SEA and whole_sea:
                total = (case["case"], "central", "drought_start_chance")
                totals[total] = totals.get(total, 0) + draws
        print(f"== {case['case']} done", flush=True)

    for (name, version), loss in region.items():
        rows += return_rows(name, "sea", "central", version, loss)
    for (name, variant, quantity), draws in totals.items():
        label = "expected_drought_starts" if quantity == "drought_start_chance" else quantity
        record = {"case": name, "ISO": "sea", "variant": variant, "quantity": label, **band(draws)}
        if name != "baseline 2023":
            then = totals["baseline 2023", "central", quantity]
            change = band(draws / then)
            record |= {"ratio": change["median"], "ratio_lb": change["lb"], "ratio_ub": change["ub"]}
        rows.append(record)
    pl.DataFrame(rows, infer_schema_length=None).write_csv(results / "projections.csv", float_precision=4)
    pl.DataFrame(flags).write_csv(results / "beyond_observed.csv", float_precision=3)
    pl.DataFrame(inputs, infer_schema_length=None).write_csv(results / "inputs.csv", float_precision=3)
    pl.DataFrame(
        [{"flow_per_rain_sd": follow, "draws": DRAWS, "sea_members_without_rows": " ".join(missing) or "none"}]
    ).write_csv(results / "settings.csv")


def main() -> None:
    skewed = "--tail" in sys.argv[1:]
    project(tail.RESULTS / "scenarios" if skewed else RESULTS, skewed=skewed)


if __name__ == "__main__":
    main()
