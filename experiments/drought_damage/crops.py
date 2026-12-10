"""
Task 8 Dec, part (b), step 1: the crop panel (yield, harvested area, production, trend producer price) for LAO, NPL, ZMB, BFA, CRI, MAR, IND.

Source: FAOSTAT bulk downloads in ``data/raw/faostat/`` (Production, Producer Prices, Value of Production).
Crops (primary crops only, CPC codes starting 01): per country the smallest set, largest first, covering at least 80% of the
country's crop gross production value (constant 2014-2016 US$, summed over 1981-2023), at most 6.
Price: FAOSTAT producer price (US$/tonne, annual value) turned into 2025 US$ with US consumer prices (EM-DAT's CPI column, 2025 = 100),
then a robust trend (Theil-Sen on ln price against year) over the years that exist, held flat outside them. A crop with fewer than
10 price years takes instead the price implied by its constant-price production value (value / production), in 2025 US$.

Usage: ``pixi run python -I experiments/drought_damage/crops.py`` (the data are downloaded files, hence -I)
Sensitivity: ``... crops.py 12 MAR IND`` allows up to 12 crops for the listed countries only and writes to the ``max12`` folder.
Output: results/2026-12-08-drought-damage/[max12/]crop_panel.parquet, crop_selection.csv
"""

import sys
import zipfile

from pathlib import Path

import numpy as np
import polars as pl

from scipy.stats import theilslopes

from climate_risk.data_functions.emdat_processing import load_emdat_events

FAO = Path("data/raw/faostat")
OUT = Path("results/2026-12-08-drought-damage")
AREAS = {
    "LAO": "Lao People's Democratic Republic",
    "NPL": "Nepal",
    "ZMB": "Zambia",
    "BFA": "Burkina Faso",
    "CRI": "Costa Rica",
    "MAR": "Morocco",
    "IND": "India",
}
YEARS = (1981, 2023)
COVER, MAX_CROPS, MIN_PRICE_YEARS = 0.80, 6, 10


def read(zip_name: str, csv_name: str) -> pl.DataFrame:
    with zipfile.ZipFile(FAO / zip_name) as bundle:
        frame = pl.read_csv(bundle.read(csv_name), encoding="utf8-lossy", infer_schema_length=50000)
    return frame.filter(pl.col("Area").is_in(list(AREAS.values())), pl.col("Year").is_between(*YEARS)).with_columns(
        pl.col("Area").replace_strict({v: k for k, v in AREAS.items()}).alias("ISO"),
        pl.col("Item Code (CPC)").str.strip_chars("'").alias("cpc"),
    )


def us_prices() -> pl.DataFrame:
    """2025 = 100 consumer price index by year, from the EM-DAT workbook's own CPI column."""
    events = load_emdat_events(Path("data")).filter(pl.col("CPI").is_not_null())
    table = events.with_columns(pl.col("date").dt.year().alias("year")).group_by("year").agg(pl.col("CPI").first())
    assert table.group_by("year").len()["len"].max() == 1
    return table.select(pl.col("year").cast(pl.Int64), pl.col("CPI").alias("cpi"))


def main(max_crops: int = MAX_CROPS, only: list[str] | None = None) -> None:
    out = OUT if only is None else OUT / f"max{max_crops}"
    out.mkdir(parents=True, exist_ok=True)
    cpi = us_prices()
    cpi_base = float(cpi.filter(pl.col("year").is_between(2014, 2016))["cpi"].mean())
    production = read(
        "Production_Crops_Livestock_E_All_Data_(Normalized).zip",
        "Production_Crops_Livestock_E_All_Data_(Normalized).csv",
    )
    crops = production.filter(pl.col("cpc").str.starts_with("01"))
    value = read(
        "Value_of_Production_E_All_Data_(Normalized).zip", "Value_of_Production_E_All_Data_(Normalized).csv"
    ).filter(
        pl.col("cpc").str.starts_with("01"),
        pl.col("Element").str.contains("constant 2014-2016"),
        pl.col("Unit") == "1000 USD",
    )
    prices = read("Prices_E_All_Data_(Normalized).zip", "Prices_E_All_Data_(Normalized).csv").filter(
        pl.col("Element") == "Producer Price (USD/tonne)", pl.col("Months") == "Annual value"
    )

    selection = []
    for iso in only or AREAS:
        mine = (
            value.filter(pl.col("ISO") == iso)
            .group_by("cpc", "Item")
            .agg(pl.col("Value").sum().alias("value_kusd"))
            .sort("value_kusd", descending=True)
        )
        total = float(mine["value_kusd"].sum())
        mine = mine.with_columns((pl.col("value_kusd") / total).alias("share")).with_columns(
            pl.col("share").cum_sum().alias("cum_share")
        )
        chosen = []
        for row in mine.iter_rows(named=True):
            chosen.append(row)
            if row["cum_share"] >= COVER or len(chosen) == max_crops:
                break
        selection += [{"ISO": iso, **row, "covered": chosen[-1]["cum_share"]} for row in chosen]
    selection_table = pl.DataFrame(selection)
    selection_table.write_csv(out / "crop_selection.csv")

    panel_parts = []
    for row in selection_table.iter_rows(named=True):
        iso, cpc = row["ISO"], row["cpc"]
        one = crops.filter(pl.col("ISO") == iso, pl.col("cpc") == cpc)
        wide = (
            one.filter(pl.col("Element").is_in(["Area harvested", "Yield", "Production"]))
            .select("Year", "Element", "Value")
            .pivot(on="Element", index="Year", values="Value", aggregate_function="first")
            .rename({"Year": "year", "Area harvested": "area_ha", "Yield": "yield_kg_ha", "Production": "production_t"})
            .sort("year")
        )
        if not {"area_ha", "yield_kg_ha", "production_t"} <= set(wide.columns):
            print("missing elements", iso, row["Item"], wide.columns)
            continue
        price = (
            prices.filter(pl.col("ISO") == iso, pl.col("cpc") == cpc)
            .select(pl.col("Year").alias("year"), pl.col("Value").alias("usd_t"))
            .join(cpi, on="year")
        )
        price = (
            price.with_columns((pl.col("usd_t") * 100.0 / pl.col("cpi")).alias("real_usd_t"))
            .drop_nulls("real_usd_t")
            .filter(pl.col("real_usd_t") > 0)
        )
        years = wide["year"].to_numpy()
        if price.height >= MIN_PRICE_YEARS:
            slope, intercept, _, _ = theilslopes(np.log(price["real_usd_t"].to_numpy()), price["year"].to_numpy())
            clamp = np.clip(years, price["year"].min(), price["year"].max())
            trend_price = np.exp(intercept + slope * clamp)
            source = f"producer price, Theil-Sen trend over {price['year'].min()}-{price['year'].max()}"
        else:
            vals = value.filter(pl.col("ISO") == iso, pl.col("cpc") == cpc).join(
                wide.select("year", "production_t"), left_on="Year", right_on="year"
            )
            implied = (vals["Value"] * 1000.0 / vals["production_t"]).drop_nulls().drop_nans()
            trend_price = np.full(len(years), float(implied.median()) * 100.0 / cpi_base)
            source = "constant-price value / production (fallback)"
        panel_parts.append(
            wide.with_columns(
                pl.lit(iso).alias("ISO"),
                pl.lit(row["Item"]).alias("crop"),
                pl.lit(cpc).alias("cpc"),
                pl.Series("trend_price_usd_t", trend_price),
                pl.lit(source).alias("price_source"),
            )
        )
    panel = pl.concat(panel_parts, how="diagonal").select(
        "ISO", "crop", "cpc", "year", "area_ha", "yield_kg_ha", "production_t", "trend_price_usd_t", "price_source"
    )
    panel.write_parquet(out / "crop_panel.parquet")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_fmt_str_lengths(50)
    print(selection_table.select("ISO", "Item", pl.col("share").round(3), pl.col("cum_share").round(3)))
    print(
        panel.group_by("ISO", "crop", "price_source")
        .agg(
            pl.col("year").min().alias("y0"),
            pl.col("year").max().alias("y1"),
            pl.len().alias("n"),
            pl.col("yield_kg_ha").null_count().alias("yield_nulls"),
            pl.col("trend_price_usd_t").mean().round(0).alias("price"),
        )
        .sort("ISO", "crop")
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:]) if len(sys.argv) > 1 else main()
