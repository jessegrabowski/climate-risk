"""
Task 13c, step 1: cereal-area-weighted drought hazards in two windows, and cereal area and yield deviations.

Weights: SPAM 2010 v2.0 harvested area, all technologies, of the cereals (wheat, rice, maize, barley, pearl and small millet, sorghum, other
cereals), 5 arc-minutes, summed onto the 0.25 degree ERA5 grid. Source: IFPRI, doi:10.7910/DVN/PRFF8V, licence CC BY 4.0.
Monthly country water balance (ERA5 rain minus Thornthwaite evapotranspiration, the pixel fields of ``drought_output/monthly_global.py``):
    crop   mean weighted by cereal harvested area     land   the existing area-weighted mean (country_monthly.parquet), kept beside it
Sowing and harvest month: the main cereal (B3's: largest mean FAOSTAT harvested area) on the SAGE calendar (Sacks et al. 2010), circular mean
over the country's cells weighted by that crop's SPAM area (observed cells first, then filled; then unweighted; then B3's month, flagged).
Hazards per harvest year t (SPEI fitted on 1979-2023, as B3), each in a crop and a land version:
    pre    SPEI-3 ending in the sowing month (the sowing before the harvest of t)
    grow   SPEI over the months from sowing to harvest (3 to 11 months), ending in the harvest month
    long   SPEI-24 ending in the sowing month
    harv6  SPEI-6 ending in the harvest month (B3's window)
Outcomes: d_prod, d_area = ln value minus the mean of its previous five years (FAOSTAT "Cereals, primary"); d_yield = d_prod - d_area.

Usage: ``pixi run python -I experiments/drought_structure/hazard_data.py``  (the monthly pass is skipped when its output exists)
Output: data/processed/drought_structure/{monthly_crop,seasons,panel}.parquet
"""

import importlib.util
import logging
import zipfile

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import rasterio
import xarray as xr

from climate_risk.data.covariate_table import PolygonReducer


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


b3 = _load("b3_data", "experiments/drought_output/b3_data.py")
mg = _load("monthly_global", "experiments/drought_output/monthly_global.py")
hz = b3.hz

RAW = Path("data/raw/drought_structure")
SPAM = RAW / "spam2010/harv_area.geotiff.zip"
OUT = Path("data/processed/drought_structure")
OLD = Path("data/processed/drought_output")
CEREALS = ["WHEA", "RICE", "MAIZ", "BARL", "PMIL", "SMIL", "SORG", "OCER"]
SPAM_OF = {
    "Wheat": ["WHEA"],
    "Rice": ["RICE"],
    "Maize (corn)": ["MAIZ"],
    "Barley": ["BARL"],
    "Sorghum": ["SORG"],
    "Millet": ["PMIL", "SMIL"],
    "Oats": ["OCER"],
    "Rye": ["OCER"],
}
YEARS = (1981, 2024)
CASES = ["MAR", "ZMB", "IND", "BFA", "LAO", "NPL", "CRI"]
_log = logging.getLogger("hazard_data")


def spam(crop: str) -> np.ndarray:
    """Harvested hectares per 5 arc-minute cell, global 2160 x 4320, north first."""
    with zipfile.ZipFile(SPAM) as z:
        name = [n for n in z.namelist() if n.upper().endswith(f"_{crop}_A.TIF")]
        assert len(name) == 1, (crop, name)
        with rasterio.MemoryFile(z.read(name[0])) as mem, mem.open() as src:
            a = src.read(1).astype("float32")
            t = src.transform
            assert abs(t.a - 1 / 12) < 1e-6 and abs(t.e + 1 / 12) < 1e-6, t
            top, left = round((90 - t.f) * 12), round((t.c + 180) * 12)
            full = np.zeros((2160, 4320), "float32")
            full[top : top + a.shape[0], left : left + a.shape[1]] = np.where(np.isfinite(a) & (a > 0), a, 0)[: 2160 - top]
    return full


def to_era5(ha: np.ndarray) -> np.ndarray:
    """Sum 5 arc-minute cells onto ERA5's 0.25 degree cells centred on multiples of 0.25 (721 x 1440, longitudes from -180)."""
    half = np.repeat(np.repeat(ha / 4, 2, 0), 2, 1)  # 1/24 degree, so that ERA5 cell edges fall on cell edges
    half = np.roll(half, 3, axis=1)
    half = np.pad(half, ((3, 3), (0, 0)))
    return half.reshape(721, 6, 1440, 6).sum(axis=(1, 3), dtype="float64")


def monthly_crop(countries: gpd.GeoDataFrame) -> None:
    total = sum(to_era5(spam(c)) for c in CEREALS)
    _log.info("cereal harvested area, million ha: %.1f", total.sum() / 1e6)
    rain, temp = mg.Series("precip", "tp", 1979), mg.Series("t2m", "t2m", 1979)
    lon = mg.wrapped(rain.longitude)
    r = PolygonReducer(countries.geometry, lon, rain.latitude)
    # weights on the ERA5 file's own axis order; divided by pixel area because the reducer multiplies by it
    row = np.round((90 - rain.latitude) * 4).astype(int)
    col = np.round((lon + 180) * 4).astype(int) % 1440
    density = total[np.ix_(row, col)] / np.maximum(np.cos(np.radians(rain.latitude)), 1e-6)[:, None]
    covered = np.nan_to_num(r.mean(density)) * np.asarray(r.weights.sum(axis=1)).ravel()
    n = (mg.REF_END - 1979 + 1) * 12
    clim = np.zeros((12, *temp.get(0).shape))
    for i in range(n):
        clim[i % 12] += temp.get(i) - 273.15
    clim /= n // 12
    heat = ((np.maximum(clim, 0) / 5) ** 1.514).sum(axis=0)
    a = 6.75e-7 * heat**3 - 7.71e-5 * heat**2 + 1.792e-2 * heat + 0.49239
    hours = mg.daylight_hours(temp.latitude)
    heat = np.where(heat > 0, heat, np.nan)
    _log.info("climatology done")
    rows = []
    for i in range(len(rain)):
        m = i % 12
        t = temp.get(i) - 273.15
        with np.errstate(invalid="ignore", divide="ignore"):
            base = 16 * (10 * np.maximum(t, 0) / heat) ** a
        pet = np.where(t >= 26.5, -415.85 + 32.24 * t - 0.43 * t**2, np.where(t > 0, base, 0.0))
        pet = np.nan_to_num(pet, nan=0.0) * (hours[m][:, None] / 12) * (mg.DAYS[m] / 30)
        p = np.maximum(rain.get(i), 0.0) * mg.DAYS[m] * 1000.0
        rows.append(
            pl.DataFrame(
                {
                    "ISO": countries["GID_0"].to_numpy(),
                    "year": 1979 + i // 12,
                    "month": m + 1,
                    "p_crop": r.weighted_mean(p, density),
                    "pet_crop": r.weighted_mean(pet, density),
                    "p_land": r.mean(p),
                    "pet_land": r.mean(pet),
                    "cereal_ha": covered,
                },
                nan_to_null=True,
            )
        )
        if m == 11 and (1979 + i // 12) % 5 == 0:
            _log.info("year %d done", 1979 + i // 12)
    table = pl.concat(rows)
    old = pl.read_parquet(OLD / "country_monthly.parquet")
    check = table.join(old, on=["ISO", "year", "month"], how="inner").drop_nulls(["p_land", "p_mm"])
    gap = float((check["p_land"] - check["p_mm"]).abs().max()), float((check["pet_land"] - check["pet_mm"]).abs().max())
    _log.info("largest gap of the land means against B3's monthly table (mm): rain %.2e, evapotranspiration %.2e", *gap)
    table.write_parquet(OUT / "monthly_crop.parquet")


def month_of(c: float, s: float) -> int | None:
    if not (np.isfinite(c) and np.isfinite(s)) or np.hypot(c, s) < 1e-6:
        return None
    doy = (np.arctan2(s, c) / (2 * np.pi) * 365.0) % 365.0
    return int(np.searchsorted(np.cumsum(b3.hz_days), doy, side="right") % 12) + 1


def seasons(countries: gpd.GeoDataFrame) -> pl.DataFrame:
    old = {r["ISO"]: r for r in pl.read_parquet(OLD / "b3_seasons.parquet").iter_rows(named=True)}
    iso = countries["GID_0"].to_list()
    reducer, stats = None, {}
    for crop, variants in b3.CROPS.items():
        area = sum(spam(c) for c in SPAM_OF[crop])
        for v in variants:
            with xr.open_dataset(RAW / f"sage_nc/{v}.crop.calendar.fill.nc", decode_times=False) as d:
                if reducer is None:
                    reducer = PolygonReducer(
                        countries.geometry, *(d[k].to_numpy().reshape(-1, 3).mean(axis=1) for k in ("longitude", "latitude"))
                    )
                obs = np.isfinite(d["index"].to_numpy())
                res = {}
                for what in ("plant", "harvest"):
                    ang = 2 * np.pi * d[what].to_numpy().astype("float32") / 365.0
                    ok = np.isfinite(ang)
                    for label, w in (("obs_area", area * obs), ("all_area", area), ("all_flat", np.ones_like(area))):
                        w = np.where(ok, w, 0)
                        for fn, f in (("c", np.cos), ("s", np.sin)):
                            x = (np.nan_to_num(f(ang)) * w).reshape(720, 3, 1440, 3).sum(axis=(1, 3))
                            res[what, label, fn] = reducer.mean(x)
                        if what == "harvest":
                            res["n", label] = reducer.mean(w.reshape(720, 3, 1440, 3).sum(axis=(1, 3)))
                stats[v] = res
            _log.info("calendar %s", v)
    out = []
    for i, code in enumerate(iso):
        if code not in old:
            continue
        crop, b3_month = old[code]["main_cereal"], old[code]["harvest_month"]
        row = {"ISO": code, "main_cereal": crop, "b3_harvest": b3_month, "source": "b3_month", "harvest": b3_month}
        row["sow"] = (b3_month - 6) % 12 + 1  # fallback: a season of six months
        if crop is not None:
            for label in ("obs_area", "all_area", "all_flat"):
                v = max(b3.CROPS[crop], key=lambda v: np.nan_to_num(stats[v]["n", label][i]))
                got = [month_of(*(stats[v][w, label, f][i] for f in "cs")) for w in ("plant", "harvest")]
                if None not in got:
                    row.update(sow=got[0], harvest=got[1], source=label, calendar=v)
                    break
        row["length"] = (row["harvest"] - row["sow"]) % 12 + 1
        out.append(row)
    return pl.DataFrame(out, infer_schema_length=None)


def hazards(monthly: pl.DataFrame, season: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for s in season.iter_rows(named=True):
        mine = monthly.filter(pl.col("ISO") == s["ISO"]).sort("year", "month")
        if mine.height != (YEARS[1] - 1979 + 1) * 12 or mine["p_land"].null_count() or mine["pet_land"].null_count():
            continue
        has_crop = mine["p_crop"].null_count() == 0 and mine["pet_crop"].null_count() == 0
        length = min(max(s["length"], 3), 11)
        cols = {}
        for kind in ("crop", "land"):
            k = kind if has_crop else "land"
            bal = (mine[f"p_{k}"] - mine[f"pet_{k}"]).to_numpy()
            x = {w: hz.spei(bal, w) for w in {3, 6, 24, length}}
            last = (np.arange(YEARS[0], YEARS[1] + 1) - 1979) * 12 + s["harvest"] - 1
            sow = last - (s["length"] - 1)
            cols |= {
                f"pre_{kind}": x[3][sow],
                f"grow_{kind}": x[length][last],
                f"long_{kind}": x[24][sow],
                f"harv6_{kind}": x[6][last],
            }
        rows.append(
            pl.DataFrame({"year": np.arange(YEARS[0], YEARS[1] + 1), **cols}, nan_to_null=True).with_columns(
                pl.lit(s["ISO"]).alias("ISO"), pl.lit(has_crop).alias("crop_weighted")
            )
        )
    return pl.concat(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    countries = gpd.read_file("data/processed/covariates/global/boundaries_country.gpkg").reset_index(drop=True)
    if not (OUT / "monthly_crop.parquet").exists():
        monthly_crop(countries)
    if not (OUT / "seasons.parquet").exists():
        seasons(countries).write_parquet(OUT / "seasons.parquet")
    season = pl.read_parquet(OUT / "seasons.parquet")
    panel = hazards(pl.read_parquet(OUT / "monthly_crop.parquet"), season)
    for element, name in (("Area harvested", "d_area"), ("Production", "d_prod")):
        f = b3.data.read_fao("Production_Crops_Livestock", ["Cereals, primary"], element)
        f = b3.trailing(f.rename({"Year": "year", "Value": "v"}).select("ISO", "year", "v"), "v", name)
        panel = panel.join(f, on=["ISO", "year"], how="left")
    panel = panel.with_columns((pl.col("d_prod") - pl.col("d_area")).alias("d_yield"))
    old = pl.read_parquet(OLD / "b3_panel.parquet")
    cov = old.group_by("ISO").agg(pl.col("arid_z", "irr_z", "income_group", "irrigated_share").first())
    panel = panel.join(cov, on="ISO", how="inner").join(
        old.select("ISO", "year", "s", "d", "s_next", "d_next", "y_cer_trail"), on=["ISO", "year"], how="left"
    )
    panel = panel.sort("ISO", "year")
    panel.write_parquet(OUT / "panel.parquet")

    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=200, float_precision=2):
        print(season.group_by("source").len(), season.filter(pl.col("ISO").is_in(CASES)))
        print("harvest month differs from B3:", season.filter(pl.col("harvest") != pl.col("b3_harvest")).height, season.height)
        fit = panel.filter(pl.col("year").is_between(1986, 2024)).drop_nulls(["d_area", "d_yield", "pre_crop", "grow_crop", "long_crop"])
        print("rows", fit.height, "countries", fit["ISO"].n_unique(), "crop weighted", fit.filter("crop_weighted")["ISO"].n_unique())
        print(fit.select(pl.col("d_area", "d_yield", "d_prod").std().name.suffix("_sd"), pl.corr("d_area", "d_yield")))
        print(panel.filter(pl.col("ISO") == "MAR", pl.col("year") >= 2012).select(
            "year", "s", "harv6_land", "harv6_crop", "pre_crop", "grow_crop", "grow_land", "long_crop", "d_area", "d_yield"))


if __name__ == "__main__":
    main()
