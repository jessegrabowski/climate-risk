"""
Task 27 Nov b, part 5: from a level of global warming to country frequency and damage multipliers.

1. Warming per CMIP6 model: global mean near-surface air temperature, 2041-2060 and 2081-2100 minus 1995-2014.
2. Pattern scaling per country: dz = slope x warming, least squares through the origin over all models, scenarios and
   windows (dz as in ``cmip6/country_deltas.py``). A fit with an intercept is reported for comparison.
3. Storms: CLIMADA's Knutson frequency scaling written per degree, factor = (1 + k/100) ** (dT/2), dT against the mean
   of the storm years 1981-2025, split between categories as ``apply_climate_scenario_knu`` does. Each country's share
   of people under 34-knot winds is multiplied by (expected share with scaled storms / expected share as observed),
   treating every historical storm as a Poisson event at 1/45 per year.
4. Multipliers, "shifted series": mean over the country's panel years of rate(x + shift) / rate(x).
       frequency  the hydro count model with rx5day and cyclone share (softplus link)
       damage     the D2 model: expected size of a priced loss
   The precipitation anomaly in the frequency model, income, population and the year effect stay as observed.

Warming levels are degrees above 1850-1900 in HadCRUT5; CMIP6 warming is counted from 1995-2014.
Central value: posterior mean multiplier at the median model slope and the median storm change. The 89% range draws
posterior samples together with one CMIP6 model's slope each; storm percentiles are shown separately.

Usage: ``pixi run python experiments/emulator/emulator.py``
"""

import logging
import sys

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl

from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "damage_hazard"))

import cyclones
import fit as damage

from nonlinear import scaling
from run import BASE, FITS, PRECIP

from climate_risk.data import cmip6_tas
from climate_risk.data.covariate_table import PolygonReducer
from climate_risk.data.global_temperature import load_global_temperature
from climate_risk.models.damage import TARGET as DAMAGE_TARGET
from climate_risk.models.frequency import TARGET
from climate_risk.models.identification import _prepare, _year_index
from climate_risk.sample import sample_or_load

CACHE = Path("data")
COVARIATES = CACHE / "processed" / "covariates"
RESULTS = Path("results/2026-11-27b-emulator")
DELTAS = Path("results/2026-11-24-cmip6-rx5day/country_deltas.parquet")
LEVELS = (1.5, 2.0, 3.0, 4.0)
SSPS = ("ssp126", "ssp245", "ssp370", "ssp585")
CDS_SSP = {"ssp1_2_6": "ssp126", "ssp2_4_5": "ssp245", "ssp3_7_0": "ssp370", "ssp5_8_5": "ssp585"}
PERCENTILES = {"p05": 0, "median": 2, "p95": 4}
RX, TC = "rx5day_popmean", "tc_share_34kt"
STORM_YEARS = np.arange(1981, 2026)
DRAWS = 1000
_log = logging.getLogger("emulator")


def model_warming() -> pl.DataFrame:
    """Warming of each model, scenario and window against its own 1995-2014."""
    series = {}
    for archive in sorted(cmip6_tas.raw_directory(CACHE).glob("*.zip")):
        model, _, experiment = archive.stem.partition("_ssp")
        experiment = f"ssp{experiment}" if experiment else "historical"
        if experiment == "historical":
            model = archive.stem.removesuffix("_historical")
        delivered, values = cmip6_tas.read_global_mean(archive)
        series[(model, experiment)] = (delivered, values)
        _log.info("%s", archive.name)
    rows = []
    for (model, experiment), (delivered, values) in series.items():
        if experiment == "historical" or (model, "historical") not in series:
            continue
        base = float(series[(model, "historical")][1].sel(year=slice(1995, 2014)).mean())
        for window, (first, last) in {"2041-2060": (2041, 2060), "2081-2100": (2081, 2100)}.items():
            part = values.sel(year=slice(first, last))
            if part.sizes["year"] < 15:
                continue
            rows.append(
                {
                    "model": model,
                    "scenario": CDS_SSP[experiment],
                    "window": window,
                    "warming": float(part.mean()) - base,
                    "member": delivered.split("_")[4],
                }
            )
    return pl.DataFrame(rows)


def pattern_slopes(warming: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """Per country: dz per degree, its spread across models and the share of variance explained."""
    deltas = pl.read_parquet(DELTAS).with_columns(pl.col("model").str.to_lowercase().str.replace_all("-", "_"))
    joined = deltas.join(warming, on=["model", "scenario", "window"], how="inner").filter(
        pl.col("dz").is_not_null() & pl.col("dz").is_not_nan()
    )
    rows, per_model = [], {}
    for (iso,), group in joined.sort("ISO", "model").group_by("ISO", maintain_order=True):
        x, y = group["warming"].to_numpy(), group["dz"].to_numpy()
        slope = float(x @ y / (x @ x))
        total = float(((y - y.mean()) ** 2).sum())
        free_slope, free_intercept = np.polyfit(x, y, 1)
        own = (
            group.group_by("model", maintain_order=True)
            .agg(((pl.col("warming") * pl.col("dz")).sum() / (pl.col("warming") ** 2).sum()).alias("slope"))["slope"]
            .to_numpy()
        )
        per_model[str(iso)] = own
        rows.append(
            {
                "ISO": iso,
                "points": group.height,
                "models": len(own),
                "dz_per_degree": slope,
                "model_median": float(np.median(own)),
                "model_p10": float(np.quantile(own, 0.1)),
                "model_p90": float(np.quantile(own, 0.9)),
                "r2_through_origin": 1 - float(((y - slope * x) ** 2).sum()) / total,
                "r2_with_intercept": 1 - float(((y - free_slope * x - free_intercept) ** 2).sum()) / total,
                "intercept": float(free_intercept),
            }
        )
    return pl.DataFrame(rows), per_model


class Storms:
    """Expected share of each country's people under 34-knot winds when storm frequencies are rescaled."""

    def __init__(self) -> None:
        cells = np.load(COVARIATES / "tc_cells.npz")
        lon, lat = cells["longitude"], cells["latitude"]
        countries = gpd.read_file(COVARIATES / "global" / "boundaries_country.gpkg").reset_index(drop=True)
        reducer = PolygonReducer(countries.geometry, lon, lat)
        lat_rank, lon_rank = np.argsort(reducer.lat_order), np.argsort(reducer.lon_order)
        flat = lat_rank[cells["row"]] * len(lon) + lon_rank[cells["column"]]
        grid = np.load(COVARIATES / "global" / "population_era5_daily_2020.npy")
        people = grid[cells["row"], cells["column"]]
        weights = reducer.weights[:, flat].tocsr() @ sparse.diags(people)
        total = np.asarray(weights.sum(axis=1)).ravel()
        self.weights = sparse.diags(np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)) @ weights
        self.isos = countries["GID_0"].to_numpy()

        attributes = np.load(COVARIATES / "tc_storm_attributes.npz")
        lookup = {s: k for k, s in enumerate(attributes["sid"])}
        blocks, order = [], []
        for year in STORM_YEARS:
            saved = np.load(COVARIATES / "tc_storm_cells" / f"{year}.npz")
            blocks.append(
                sparse.csr_matrix(
                    (np.ones(len(saved["storm"])), (saved["storm"], saved["cell"])),
                    shape=(len(saved["sid"]), len(flat)),
                )
            )
            order += [lookup[str(s)] for s in saved["sid"]]
        self.hits = sparse.vstack(blocks).tocsr()
        self.basin = attributes["basin"][order]
        self.category = attributes["category"][order]
        self.knutson_basins = list(attributes["knutson_basins"])
        self.all_table, self.strong_table = attributes["knutson_all"], attributes["knutson_cat45"]

    def factors(self, warming: float, percentile: int) -> np.ndarray:
        """Frequency factor of every storm for a warming relative to the storm years."""
        out = np.ones(len(self.basin))
        for position, basin in enumerate(self.knutson_basins):
            mine = self.basin == basin
            all_change = (1 + self.all_table[position][percentile] / 100) ** (warming / 2) - 1
            strong_change = (1 + self.strong_table[position][percentile] / 100) ** (warming / 2) - 1
            weak = mine & (self.category >= 0) & (self.category <= 3)
            strong = mine & (self.category >= 4)
            total = mine & (self.category >= 0)
            weak_change = (all_change * total.sum() - strong_change * strong.sum()) / weak.sum()
            if weak_change <= -1:
                raise ValueError(f"{basin}: weak storms would get a negative frequency at {warming:.2f} C")
            out[weak] = 1 + weak_change
            out[strong] = 1 + strong_change
        return out

    def share(self, factors: np.ndarray) -> np.ndarray:
        """Expected yearly share of people reached, per country."""
        rate = self.hits.T @ factors / len(STORM_YEARS)
        return np.asarray(self.weights @ (-np.expm1(-rate))).ravel()

    def ratios(self, warming: float, percentile: int) -> dict[str, float]:
        base = self.share(np.ones(len(self.basin)))
        future = self.share(self.factors(warming, percentile))
        ratio = np.divide(future, base, out=np.ones_like(base), where=base > 0)
        return dict(zip(self.isos, ratio, strict=True))


class Response:
    """One fitted model's linear predictor, ready to shift rx5day and cyclone share."""

    def __init__(self, panel: pl.DataFrame, features: list[str], idata, target: str, *, damage_model: bool) -> None:
        prepared = damage.prepare(panel, features) if damage_model else _prepare(panel, features, [target])
        assert np.allclose(idata["observed_data"][target].to_numpy(), prepared[target].to_numpy())
        self.damage_model = damage_model
        self.x = prepared[[f"{f}__standardized" for f in features]].to_numpy()
        _, self.scale = scaling(prepared, [RX, TC])
        self.rx_at, self.tc_at = features.index(RX), features.index(TC)
        self.rx, self.tc = prepared[RX].to_numpy(), prepared[TC].to_numpy()
        self.isos = np.array(sorted(prepared["ISO"].unique()))
        self.iso_index = np.searchsorted(self.isos, prepared["ISO"].to_numpy())
        _, self.year_index = _year_index(prepared)
        posterior = idata["posterior"].to_dataset().stack(sample=("chain", "draw"))
        keep = np.linspace(0, posterior.sizes["sample"] - 1, DRAWS).astype(int)
        posterior = posterior.isel(sample=keep).transpose("sample", ...)
        country = next(name for name in ("country_effect", "country") if name in posterior)
        self.country = posterior[country].transpose("sample", "ISO").to_numpy()
        self.year = posterior["year_effect"].transpose("sample", "year").to_numpy()
        self.beta = posterior["beta"].transpose("sample", "feature").to_numpy()
        # Highest values any country-year of the panel reached, for the extrapolation flags.
        self.max_rx, self.min_rx, self.max_tc = float(self.rx.max()), float(self.rx.min()), float(self.tc.max())

    def multipliers(self, iso: str, dz: np.ndarray, storm_ratio: float) -> np.ndarray:
        """Per draw: mean over the country's years of the shifted over the observed rate. ``dz`` has one per draw."""
        position = int(np.searchsorted(self.isos, iso))
        mine = self.iso_index == position
        linear = self.country[:, [position]] + self.year[:, self.year_index[mine]] + self.beta @ self.x[mine].T
        rain = self.beta[:, self.rx_at] * dz / self.scale[0]
        storm = np.outer(self.beta[:, self.tc_at], self.tc[mine] * (storm_ratio - 1) / self.scale[1])
        shifted = linear + rain[:, None] + storm
        before, after = np.logaddexp(0.0, linear), np.logaddexp(0.0, shifted)  # softplus
        ratio = np.exp(after - before) if self.damage_model else after / before
        return ratio.mean(axis=1)

    def flags(self, iso: str, dz: float, storm_ratio: float) -> dict[str, bool]:
        mine = self.iso_index == int(np.searchsorted(self.isos, iso))
        return {
            "rx5day_beyond_observed": bool(
                (self.rx[mine] + dz).max() > self.max_rx or (self.rx[mine] + dz).min() < self.min_rx
            ),
            "cyclone_share_beyond_observed": bool((self.tc[mine] * storm_ratio).max() > min(self.max_tc, 1.0)),
        }


def interval(draws: np.ndarray, mass: float = 0.89) -> tuple[float, float]:
    """Narrowest interval holding ``mass`` of the draws."""
    ordered = np.sort(draws)
    width = int(np.ceil(mass * len(ordered)))
    spans = ordered[width - 1 :] - ordered[: len(ordered) - width + 1]
    start = int(np.argmin(spans))
    return float(ordered[start]), float(ordered[start + width - 1])


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    warming = model_warming()
    warming.write_csv(RESULTS / "warming_by_model.csv")
    slopes, per_model = pattern_slopes(warming)
    slopes.write_csv(RESULTS / "pattern_slopes.csv")

    observed = load_global_temperature(CACHE)
    preindustrial = float(observed.filter(pl.col("year").is_between(1850, 1900))["gmst"].mean())
    reference = float(observed.filter(pl.col("year").is_between(1995, 2014))["gmst"].mean()) - preindustrial
    storm_base = float(observed.filter(pl.col("year").is_between(1981, 2025))["gmst"].mean()) - preindustrial
    pl.DataFrame(
        [{"warming_1995_2014": reference, "warming_storm_years_1981_2025": storm_base, "reference": "1850-1900"}]
    ).write_csv(RESULTS / "baselines.csv")

    frequency_panel = cyclones.panel_with_cyclones()
    frequency_features = [*BASE, *PRECIP, TC]
    damage_panel = damage.build_panel()
    saved = {
        "frequency": (FITS / "tc_hydro_A0_tc.nc", frequency_panel, frequency_features, TARGET, False),
        "damage": (damage.FITS / "D2.nc", damage_panel, damage.SPECS["D2"]["features"], DAMAGE_TARGET, True),
    }
    storms = Storms()
    rng = np.random.default_rng(1)

    # The cases: fixed warming levels, then each scenario and window at its median model warming.
    cases = [{"case": f"{level} C", "scenario": None, "window": None, "level": level} for level in LEVELS]
    medians = (
        warming.group_by("scenario", "window")
        .agg(
            pl.col("warming").median(),
            pl.col("warming").quantile(0.1).alias("p10"),
            pl.col("warming").quantile(0.9).alias("p90"),
            pl.len().alias("models"),
        )
        .sort("scenario", "window")
    )
    medians.with_columns((pl.col("warming") + reference).alias("above_1850_1900")).write_csv(
        RESULTS / "warming_by_scenario.csv"
    )
    cases += [
        {
            "case": f"{r['scenario']} {r['window']}",
            "scenario": r["scenario"],
            "window": r["window"],
            "level": r["warming"] + reference,
        }
        for r in medians.iter_rows(named=True)
    ]

    ratios = {
        (case["case"], name): storms.ratios(case["level"] - storm_base, index)
        for case in cases
        for name, index in PERCENTILES.items()
    }
    rows = []
    for kind, (path, panel, features, target, is_damage) in saved.items():  # one fit in memory at a time
        assert path.exists(), f"{path} is missing; the emulator does not refit"
        model = (
            damage.build_model(panel, **damage.SPECS["D2"])
            if is_damage
            else cyclones.build_hazard_model(panel, features, target=target)
        )
        idata = sample_or_load(str(path), model=model, sample_kwargs=damage.SAMPLE_KWARGS)
        response = Response(panel, features, idata, target, damage_model=is_damage)
        del idata, model
        for iso in response.isos:
            if iso not in per_model:
                continue
            own = per_model[iso]
            central_slope = float(np.median(own))
            for case in cases:
                delta = case["level"] - reference
                dz = central_slope * delta
                storm = {name: float(ratios[(case["case"], name)].get(iso, 1.0)) for name in PERCENTILES}
                central = response.multipliers(iso, np.full(DRAWS, dz), storm["median"])
                spread = response.multipliers(iso, rng.choice(own, DRAWS) * delta, storm["median"])
                low, high = interval(spread)
                rows.append(
                    {
                        "ISO": iso,
                        "model": kind,
                        "case": case["case"],
                        "warming_above_1850_1900": case["level"],
                        "dz": dz,
                        "storm_share_ratio": storm["median"],
                        "multiplier": float(central.mean()),
                        "lb89": low,
                        "ub89": high,
                        "multiplier_storm_p05": float(
                            response.multipliers(iso, np.full(DRAWS, dz), storm["p05"]).mean()
                        ),
                        "multiplier_storm_p95": float(
                            response.multipliers(iso, np.full(DRAWS, dz), storm["p95"]).mean()
                        ),
                        **response.flags(iso, dz, storm["median"]),
                    }
                )
        _log.info("%s done", kind)
    table = pl.DataFrame(rows)
    is_level = pl.col("case").str.ends_with(" C")
    table.filter(is_level).write_csv(RESULTS / "multipliers_by_warming.csv", float_precision=4)
    table.filter(~is_level).write_csv(RESULTS / "multipliers_by_scenario.csv", float_precision=4)

    summary = table.group_by("model", "case", maintain_order=True).agg(
        pl.len().alias("countries"),
        pl.col("multiplier").median().alias("median_country"),
        pl.col("multiplier").quantile(0.1).alias("p10_country"),
        pl.col("multiplier").quantile(0.9).alias("p90_country"),
        ((pl.col("lb89") > 1).sum()).alias("countries_clearly_up"),
        ((pl.col("ub89") < 1).sum()).alias("countries_clearly_down"),
        pl.col("rx5day_beyond_observed").sum(),
        pl.col("cyclone_share_beyond_observed").sum(),
    )
    summary.write_csv(RESULTS / "overview.csv")
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(12)
    print(medians, summary, sep="\n", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
