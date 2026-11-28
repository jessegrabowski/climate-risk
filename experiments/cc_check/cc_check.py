"""
Task 2026-11-28: does the CMIP6 rx5day response follow the Clausius-Clapeyron rule of about 7% per degree?

Per model, scenario, window and country: the change in population-weighted annual rx5day (from
``cmip6/country_deltas.py``) and the change in the same model's population-weighted near-surface air temperature, both
against 1995-2014 on the same weights (GHS-POP 2020 on the ERA5 lattice). Also compared with global warming
(``emulator/emulator.py``). Percent per degree is compounding: 100 x ((1 + change) ** (1 / warming) - 1).

Usage: ``pixi run python experiments/cc_check/cc_check.py``
Output: results/2026-11-28-cc-check/ (countries.csv, tables, a map); every point in data/processed/covariates/cc_check_points.csv
"""

import logging
import sys
import zipfile

from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import polars as pl
import xarray as xr

from matplotlib import pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cmip6"))

from country_deltas import HISTORICAL, WINDOWS, to_lattice

from climate_risk.config.registry import load_place, resolve_isos
from climate_risk.data import cmip6, cmip6_tas
from climate_risk.data.covariate_table import PolygonReducer
from climate_risk.data_functions.emdat_processing import load_emdat_events
from climate_risk.data_functions.shapefiles_data_loader import load_shapefile
from climate_risk.replication_data import create_replication_data

CACHE = Path("data")
GLOBAL = CACHE / "processed" / "covariates" / "global"
RESULTS = Path("results/2026-11-28-cc-check")
DELTAS = Path("results/2026-11-24-cmip6-rx5day/country_deltas.parquet")
WARMING = Path("results/2026-11-27b-emulator/warming_by_model.csv")
CDS_SSP = {"ssp1_2_6": "ssp126", "ssp2_4_5": "ssp245", "ssp3_7_0": "ssp370", "ssp5_8_5": "ssp585"}
SMALLEST_WARMING = 0.5  # degrees; below this a ratio is mostly noise
CC = 7.0
CLASSES = ("below 0", "0 to 5", "5 to 9 (near 7)", "above 9")
COLOURS = ("#8c510a", "#dfc27d", "#bdbdbd", "#2166ac")
CASES = ["LAO", "NPL", "CRI", "BFA", "ZMB", "MAR"]
_log = logging.getLogger("cc_check")


def local_warming(
    isos: list[str], reducer: PolygonReducer, weights: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> pl.DataFrame:
    """Population-weighted warming of each country, per model, scenario and window."""
    series: dict[tuple[str, str], tuple[str, np.ndarray, np.ndarray]] = {}
    for archive in sorted(cmip6_tas.raw_directory(CACHE).glob("*.zip")):
        if archive.stem.endswith("_historical"):
            model, experiment = archive.stem.removesuffix("_historical"), "historical"
        else:
            model, _, rest = archive.stem.partition("_ssp")
            experiment = CDS_SSP[f"ssp{rest}"]
        delivered, field = cmip6_tas.read_annual_field(archive)
        values = reducer.weighted_mean(to_lattice(field, lon, lat), weights)
        series[(model, experiment)] = (delivered.split("_")[4], field["year"].to_numpy(), values)
        _log.info("%s", archive.name)
    rows = []
    for (model, experiment), (member, years, values) in series.items():
        if experiment == "historical" or (model, "historical") not in series:
            continue
        _, base_years, base_values = series[(model, "historical")]
        base = base_values[(base_years >= HISTORICAL[0]) & (base_years <= HISTORICAL[1])].mean(axis=0)
        for window, (first, last) in WINDOWS.items():
            mask = (years >= first) & (years <= last)
            if mask.sum() < 15:
                continue
            change = values[mask].mean(axis=0) - base
            rows.append(
                pl.DataFrame(
                    {
                        "model": model,
                        "scenario": experiment,
                        "window": window,
                        "ISO": isos,
                        "local": change,
                        "tas_member": member,
                    }
                )
            )
    return pl.concat(rows)


def rain_members() -> pl.DataFrame:
    """The ensemble member behind each rx5day series."""
    rows = []
    for archive in sorted(cmip6.raw_directory(CACHE).glob("*.bin")):
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                if not name.endswith(".nc"):
                    continue
                model, experiment = cmip6.split_name(name)
                if experiment == "historical":
                    continue
                member = next(part for part in name.split("_") if part.startswith("r") and "i1p" in part)
                scenario = CDS_SSP.get(experiment, experiment)
                rows.append({"model": model.lower().replace("-", "_"), "scenario": scenario, "rain_member": member})
    return pl.DataFrame(rows).unique(["model", "scenario"])


def r_squared(x: np.ndarray, y: np.ndarray, *, intercept: bool) -> float:
    """Share of the variance of ``y`` explained by a straight line in ``x``."""
    if intercept:
        slope, level = np.polyfit(x, y, 1)
    else:
        slope, level = float(x @ y / (x @ x)), 0.0
    return 1 - float(((y - level - slope * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def per_degree(column: str) -> pl.Expr:
    return (
        pl.when(pl.col(column) >= SMALLEST_WARMING)
        .then(((1 + pl.col("rel_change_mean")) ** (1 / pl.col(column)) - 1) * 100)
        .otherwise(None)
    )


def classify(column: str) -> pl.Expr:
    value = pl.col(column)
    return (
        pl.when(value < 0)
        .then(pl.lit(CLASSES[0]))
        .when(value < 5)
        .then(pl.lit(CLASSES[1]))
        .when(value <= 9)
        .then(pl.lit(CLASSES[2]))
        .otherwise(pl.lit(CLASSES[3]))
    )


def draw_map(table: pl.DataFrame) -> None:
    world = load_shapefile("world", CACHE)
    colour = {iso: COLOURS[CLASSES.index(name)] for iso, name in table.select("ISO", "class_local").iter_rows()}
    figure, axes = plt.subplots(figsize=(13, 6.4))
    world.plot(
        ax=axes, color=[colour.get(iso, "#ffffff") for iso in world["ISO_A3"]], edgecolor="#555555", linewidth=0.2
    )
    handles = [Patch(facecolor=c, edgecolor="#555555", label=n) for c, n in zip(COLOURS, CLASSES, strict=True)]
    handles.append(Patch(facecolor="#ffffff", edgecolor="#555555", label="no result"))
    axes.legend(handles=handles, title="% per degree of local warming", loc="lower left", frameon=False)
    axes.set_ylim(-58, 85)
    axes.set_axis_off()
    axes.set_title("Change in the wettest 5 days of the year per degree of local warming (CMIP6, median)")
    figure.text(0.99, 0.01, "Boundaries: World Bank Official Boundaries (CC BY 4.0)", ha="right", fontsize=7)
    figure.tight_layout()
    figure.savefig(RESULTS / "cc_map.png", dpi=150)
    plt.close(figure)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = create_replication_data(CACHE)
    wanted = set(panel["ISO"].unique().to_list())
    boundaries = gpd.read_file(GLOBAL / "boundaries_country.gpkg").reset_index(drop=True)
    boundaries = boundaries[boundaries["GID_0"].isin(wanted)].reset_index(drop=True)
    isos = boundaries["GID_0"].tolist()
    with xr.open_dataset(GLOBAL / "era5_daily_2020.nc") as template:
        lon, lat = template["longitude"].to_numpy(), template["latitude"].to_numpy()
    reducer = PolygonReducer(boundaries.geometry, lon, lat)
    weights = np.load(GLOBAL / "population_era5_daily_2020.npy")

    local = local_warming(isos, reducer, weights, lon, lat)
    overall = pl.read_csv(WARMING).select("model", "scenario", "window", pl.col("warming").alias("global"))
    rain = pl.read_parquet(DELTAS).with_columns(pl.col("model").str.to_lowercase().str.replace_all("-", "_"))
    keys = ["model", "scenario", "window"]
    points = (
        rain.select(*keys, "ISO", "rel_change_mean")
        .join(local, on=[*keys, "ISO"], how="inner")
        .join(overall, on=keys, how="inner")
        .join(rain_members(), on=["model", "scenario"], how="left")
        .filter(pl.all_horizontal(pl.col(c).is_finite() for c in ["rel_change_mean", "local", "global"]))
        .with_columns(per_degree("local").alias("per_local"), per_degree("global").alias("per_global"))
        .sort("ISO", *keys)
    )
    points.write_csv(CACHE / "processed" / "covariates" / "cc_check_points.csv", float_precision=5)

    rows = []
    for (iso,), group in points.group_by("ISO", maintain_order=True):
        y = group["rel_change_mean"].to_numpy()
        row = {"ISO": iso, "points": group.height, "models": group["model"].n_unique()}
        for name in ["local", "global"]:
            ratios = group[f"per_{name}"].drop_nulls().to_numpy()
            x = group[name].to_numpy()
            row |= {
                f"median_per_{name}": float(np.median(ratios)),
                f"p10_per_{name}": float(np.quantile(ratios, 0.1)),
                f"p90_per_{name}": float(np.quantile(ratios, 0.9)),
                f"used_{name}": len(ratios),
                f"median_warming_ratio_{name}": float(np.median(x / group["global"].to_numpy())),
                f"r2_{name}": r_squared(x, y, intercept=False),
                f"r2_intercept_{name}": r_squared(x, y, intercept=True),
            }
        rows.append(row)
    countries = pl.DataFrame(rows).with_columns(
        classify("median_per_local").alias("class_local"), classify("median_per_global").alias("class_global")
    )
    names = load_emdat_events(CACHE).select("ISO", pl.col("Country").alias("country")).unique("ISO", keep="first")
    countries = countries.join(names, on="ISO", how="left")
    countries.write_csv(RESULTS / "countries.csv", float_precision=3)
    draw_map(countries)

    sea = resolve_isos(load_place("sea"))
    countries.filter(pl.col("ISO").is_in([*CASES, *sea])).write_csv(RESULTS / "focus.csv", float_precision=3)
    people = panel.filter(pl.col("date").dt.year() == 2020).select("ISO", "population")
    weighted = countries.join(people, on="ISO", how="left")
    for name in ["local", "global"]:
        weighted.group_by(f"class_{name}").agg(
            pl.len().alias("countries"),
            (pl.col("population").sum() / weighted["population"].sum()).alias("population_share"),
        ).sort(f"class_{name}").write_csv(RESULTS / f"classes_{name}.csv", float_precision=3)

    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=220, float_precision=2):
        _log.info("points %d, models %d, countries %d", points.height, points["model"].n_unique(), countries.height)
        _log.info(
            "member mismatch: %s",
            points.filter(pl.col("tas_member") != pl.col("rain_member")).select("model", "scenario").unique().rows(),
        )
        _log.info("no rain member: %d", points["rain_member"].null_count())
        _log.info(
            "small local warming points %d, global %d",
            points["per_local"].null_count(),
            points["per_global"].null_count(),
        )
        numeric = [c for c in countries.columns if c.startswith(("median", "p10", "p90", "r2"))]
        _log.info(
            "median across countries\n%s", countries.select(pl.col(numeric).median()).transpose(include_header=True)
        )
        for name in ["local", "global"]:
            _log.info("%s\n%s", name, pl.read_csv(RESULTS / f"classes_{name}.csv"))
        _log.info(
            "local better R2 (origin) %d, (intercept) %d",
            countries.filter(pl.col("r2_local") > pl.col("r2_global")).height,
            countries.filter(pl.col("r2_intercept_local") > pl.col("r2_intercept_global")).height,
        )
        _log.info(
            "range entirely below 7: %d, above 7: %d",
            countries.filter(pl.col("p90_per_local") < CC).height,
            countries.filter(pl.col("p10_per_local") > CC).height,
        )
        _log.info(
            "below 0.1 R2: local %d global %d",
            countries.filter(pl.col("r2_local") < 0.1).height,
            countries.filter(pl.col("r2_global") < 0.1).height,
        )
        _log.info(
            "focus\n%s",
            pl.read_csv(RESULTS / "focus.csv").select(
                "ISO",
                "median_per_local",
                "p10_per_local",
                "p90_per_local",
                "median_per_global",
                "p10_per_global",
                "p90_per_global",
                "r2_local",
                "r2_global",
                "median_warming_ratio_local",
            ),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    matplotlib.use("Agg")
    main()
