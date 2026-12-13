"""
Track B3 data (plan: PGR/drought-output-track-b-plan-2026-12-10.md, rules fixed before any run).

Hazard window: SPEI-6 ending in the harvest month of each country's main cereal. Main cereal = the cereal with the largest mean
FAOSTAT harvested area 1981-2023 (wheat, rice, maize, barley, sorghum, millet, oats, rye). Harvest month = circular mean of the SAGE crop
calendar harvest day (Sacks et al. 2010, 5-minute filled maps, first season) over the country, using cells with observations where the
country has any, else the filled cells; wheat/barley/oats take the winter or spring map, whichever has more observed cells in the country.
Countries with no cereal area or calendar value fall back to the section 3 rule (last month of the six rainiest), flagged.
Hazard terms: s = SPEI-6 (not re-z-scored), d = max(0, -1 - s) (depth below SPEI -1); *_next = next year's values (placebo).
Outcomes (deviations, past values only):
    y_cer_trail    ln cereal production (FAOSTAT item "Cereals, primary", t) minus mean of its previous 5 years     (main)
    y_cer_growth   ln growth of cereal production minus the mean of the previous 10 years' growth
    y_o1_trail, y_o4_trail    agricultural production value and value added, same as y_cer_trail
Covariates: aridity index z-scored over countries; irrigated share of cropland (FAOSTAT item 6690, mean 2000-2021) z-scored,
countries without it set to 0 (the mean) and flagged.

Usage: ``pixi run python -I experiments/drought_output/b3_data.py``
Output: data/processed/drought_output/b3_panel.parquet, b3_seasons.parquet
"""

import importlib.util
import zipfile

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import xarray as xr

from climate_risk.data.covariate_table import PolygonReducer

_here = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, _here / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


data = _load("output_data", "data.py")
hz = _load("output_hazards", "hazards.py")

PROCESSED = Path("data/processed/drought_output")
RESULTS = Path("results/2026-12-09-drought-output")
CALENDAR = Path("data/raw/sage_crop_calendar/nc")
LANDUSE = Path("data/raw/faostat_landuse/Inputs_LandUse_E_All_Data_(Normalized).zip")
CROPS = {
    "Wheat": ["Wheat", "Wheat.Winter"],
    "Rice": ["Rice"],
    "Maize (corn)": ["Maize"],
    "Barley": ["Barley", "Barley.Winter"],
    "Sorghum": ["Sorghum"],
    "Millet": ["Millet"],
    "Oats": ["Oats", "Oats.Winter"],
    "Rye": ["Rye.Winter"],
}
YEARS = (1981, 2024)


def calendar_by_country(countries: gpd.GeoDataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Per calendar map: per country, cos and sin of the harvest day (observed cells; filled cells) and the observed cell count."""
    out, reducer = {}, None
    for name in sorted({v for vs in CROPS.values() for v in vs}):
        d = xr.open_dataset(CALENDAR / f"{name}.crop.calendar.fill.nc", decode_times=False)
        lat, lon = d["latitude"].to_numpy(), d["longitude"].to_numpy()
        angle = 2 * np.pi * d["harvest"].to_numpy().astype("float32") / 365.0
        observed = np.isfinite(d["index"].to_numpy())
        d.close()

        def block(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            b = a.reshape(a.shape[0] // 3, 3, a.shape[1] // 3, 3)
            total = np.nansum(b, axis=(1, 3))
            n = np.isfinite(b).sum(axis=(1, 3))
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(n > 0, total / n, np.nan), n

        latc = lat.reshape(-1, 3).mean(axis=1)
        lonc = lon.reshape(-1, 3).mean(axis=1)
        if reducer is None:
            reducer = PolygonReducer(countries.geometry, lonc, latc)
        res = {}
        for label, mask in (("obs", observed), ("all", np.ones_like(observed))):
            c, _ = block(np.where(mask, np.cos(angle), np.nan))
            s, _ = block(np.where(mask, np.sin(angle), np.nan))
            res[f"cos_{label}"] = reducer.mean(c)
            res[f"sin_{label}"] = reducer.mean(s)
        res["n_obs"] = np.nan_to_num(reducer.mean(block(np.where(observed, 1.0, np.nan))[1].astype(float)))
        out[name] = res
        print("calendar", name, flush=True)
    return out


def harvest_month(cal: dict, variants: list[str], i: int) -> int | None:
    pick = max(variants, key=lambda v: cal[v]["n_obs"][i]) if len(variants) > 1 else variants[0]
    for label in ("obs", "all"):
        c, s = cal[pick][f"cos_{label}"][i], cal[pick][f"sin_{label}"][i]
        if np.isfinite(c) and np.isfinite(s) and np.hypot(c, s) > 1e-6:
            doy = (np.arctan2(s, c) / (2 * np.pi) * 365.0) % 365.0
            return int(np.searchsorted(np.cumsum(hz_days), doy, side="right") % 12) + 1
    return None


hz_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def irrigation() -> pl.DataFrame:
    with zipfile.ZipFile(LANDUSE) as bundle:
        frame = pl.read_csv(
            bundle.read("Inputs_LandUse_E_All_Data_(Normalized).csv"), encoding="utf8-lossy", infer_schema_length=50000
        )
    mapping = data.country_map()
    frame = frame.filter(
        pl.col("Item Code") == 6690, pl.col("Element Code") == 7252, pl.col("Year").is_between(2000, 2021)
    )
    frame = frame.with_columns(
        pl.col("Area").map_elements(lambda a: mapping.get(data.norm(a)), return_dtype=pl.Utf8).alias("ISO")
    )
    frame = frame.filter(pl.col("ISO").is_not_null(), pl.col("Area") != "China")
    return frame.group_by("ISO").agg(pl.col("Value").cast(pl.Float64).mean().clip(0, 100).alias("irrigated_share"))


def trailing(df: pl.DataFrame, value: str, name: str) -> pl.DataFrame:
    """ln y_t minus mean(ln y_{t-5..t-1}); needs all five previous years."""
    rows = []
    for (iso,), g in df.filter(pl.col(value) > 0).group_by(["ISO"]):
        series = dict(zip(g["year"].to_list(), np.log(g[value].to_numpy()), strict=True))
        for year, v in series.items():
            prev = [series.get(year - k) for k in range(1, 6)]
            if all(p is not None for p in prev):
                rows.append({"ISO": iso, "year": year, name: float(v - np.mean(prev))})
    return pl.DataFrame(rows)


def growth(df: pl.DataFrame, value: str, name: str) -> pl.DataFrame:
    rows = []
    for (iso,), g in df.filter(pl.col(value) > 0).group_by(["ISO"]):
        series = dict(zip(g["year"].to_list(), np.log(g[value].to_numpy()), strict=True))
        gr = {y: series[y] - series[y - 1] for y in series if y - 1 in series}
        for year, v in gr.items():
            prev = [gr.get(year - k) for k in range(1, 11)]
            if all(p is not None for p in prev):
                rows.append({"ISO": iso, "year": year, name: float(v - np.mean(prev))})
    return pl.DataFrame(rows)


def main() -> None:
    countries = gpd.read_file("data/processed/covariates/global/boundaries_country.gpkg").reset_index(drop=True)
    iso = countries["GID_0"].to_list()
    production = data.read_fao("Production_Crops_Livestock", ["Cereals, primary"], "Production").rename(
        {"Year": "year", "Value": "cereal_t"}
    )
    area = data.read_fao("Production_Crops_Livestock", list(CROPS), "Area harvested")
    weight = area.filter(pl.col("Year").is_between(1981, 2023)).group_by("ISO", "Item").agg(pl.col("Value").mean())
    cal = calendar_by_country(countries)
    fallback = dict(pl.read_csv(RESULTS / "seasons.csv").select("ISO", "last_month").iter_rows())
    seasons = []
    for i, code in enumerate(iso):
        mine = weight.filter(pl.col("ISO") == code).drop_nulls("Value").sort("Value", descending=True)
        crop, month = None, None
        for row in mine.iter_rows(named=True):
            month = harvest_month(cal, CROPS[row["Item"]], i)
            crop = row["Item"]
            break
        source = "calendar"
        if month is None:
            month, source = fallback.get(code), "rainy_season"
        if month is not None:
            seasons.append({"ISO": code, "main_cereal": crop, "harvest_month": int(month), "source": source})
    seasons = pl.DataFrame(seasons)
    seasons.write_parquet(PROCESSED / "b3_seasons.parquet")

    monthly = pl.read_parquet(PROCESSED / "country_monthly.parquet").sort("ISO", "year", "month")
    hazard = []
    for code, month in seasons.select("ISO", "harvest_month").iter_rows():
        mine = monthly.filter(pl.col("ISO") == code)
        if mine.height != (YEARS[1] - 1979 + 1) * 12:
            continue
        index = hz.spei(mine["p_mm"].to_numpy() - mine["pet_mm"].to_numpy(), 6)
        for year in range(YEARS[0], YEARS[1] + 1):
            hazard.append({"ISO": code, "year": year, "s": float(index[(year - 1979) * 12 + month - 1])})
    hazard = (
        pl.DataFrame(hazard)
        .with_columns(pl.col("s").fill_nan(None))
        .with_columns((-1 - pl.col("s")).clip(0).alias("d"))
    )
    nxt = hazard.select(
        "ISO", (pl.col("year") - 1).alias("year"), pl.col("s").alias("s_next"), pl.col("d").alias("d_next")
    )
    hazard = hazard.join(nxt, on=["ISO", "year"], how="left")

    cy = pl.read_parquet(PROCESSED / "country_year.parquet")
    outcomes = [
        trailing(production.select("ISO", "year", "cereal_t"), "cereal_t", "y_cer_trail"),
        growth(production.select("ISO", "year", "cereal_t"), "cereal_t", "y_cer_growth"),
        trailing(cy.select("ISO", "year", "fao_agriculture_usd2025"), "fao_agriculture_usd2025", "y_o1_trail"),
        trailing(cy.select("ISO", "year", "agri_va_usd2025"), "agri_va_usd2025", "y_o4_trail"),
    ]
    panel = hazard
    for o in outcomes:
        panel = panel.join(o, on=["ISO", "year"], how="left")
    groups = (
        pl.read_parquet(PROCESSED / "groups.parquet")
        .drop_nulls("income_group")
        .select("ISO", "income_group", "aridity")
    )
    panel = panel.join(groups, on="ISO", how="inner").join(irrigation(), on="ISO", how="left")
    per = panel.group_by("ISO").agg(pl.col("aridity").first(), pl.col("irrigated_share").first())
    per = per.with_columns(
        ((pl.col("aridity") - pl.col("aridity").mean()) / pl.col("aridity").std()).alias("arid_z"),
        ((pl.col("irrigated_share") - pl.col("irrigated_share").mean()) / pl.col("irrigated_share").std())
        .fill_null(0.0)
        .alias("irr_z"),
        pl.col("irrigated_share").is_null().alias("irr_missing"),
    )
    panel = panel.join(per.select("ISO", "arid_z", "irr_z", "irr_missing"), on="ISO").sort("ISO", "year")
    panel.write_parquet(PROCESSED / "b3_panel.parquet")

    cases = ["MAR", "ZMB", "IND", "BFA", "LAO", "NPL", "CRI"]
    pl.Config.set_tbl_rows(20)
    print(seasons.group_by("source").len(), seasons.filter(pl.col("ISO").is_in(cases)))
    print("countries in panel:", per.height, "| irrigation share missing:", int(per["irr_missing"].sum()))
    for c in ("y_cer_trail", "y_cer_growth", "y_o1_trail", "y_o4_trail"):
        sub = panel.filter(pl.col("year").is_between(1986, 2023)).drop_nulls([c, "s", "s_next"])
        print(c, sub.height, "rows", sub["ISO"].n_unique(), "countries, sd", round(float(sub[c].std()), 3))
    print(
        panel.filter(pl.col("ISO") == "MAR", pl.col("year").is_between(2016, 2024)).select(
            "year", "s", "d", "y_cer_trail", "y_o4_trail", "irr_z", "arid_z"
        )
    )


if __name__ == "__main__":
    main()
