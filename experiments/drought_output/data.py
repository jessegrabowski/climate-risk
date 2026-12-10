"""
Task 9 Dec, section 1: the data for the drought output-loss model, one country-year table.

Sources (all on disk, see ``data/raw/``):
    FAOSTAT Value of Production   gross production value, items Agriculture / Crops / Livestock, constant 2014-2016 US$ (FAO)
    FAOSTAT Production (Stocks)   head of cattle, sheep, goats and camels, turned into tropical livestock units (TLU)
    World Bank WDI NV.AGR.TOTL.KD agriculture, forestry and fishing value added, constant 2015 US$ (national accounts as the
                                  World Bank republishes them; the UN National Accounts Main Aggregates are the other option)
    World Bank real GDP           ``data/world_bank.parquet`` (NY.GDP.MKTP.KD, constant 2015 US$)
    HarvestStat Africa v1.2       sub-national area, production and yield, Burkina Faso and Zambia (Dryad, CC0)
Prices: everything in 2025 US$. FAOSTAT constant 2014-2016 US$ is moved to 2025 with US consumer prices (EM-DAT's CPI column,
2025 = 100, mean of 2014-2016); World Bank constant 2015 US$ with 100 / 73.6208 as in the damage model.
TLU weights (Chilonda and Otte 2006; FAO standard animal of 250 kg): cattle 0.70, sheep 0.10, goats 0.10, camels 1.00.
FAOSTAT areas are matched to ISO3 by name against the World Bank country list plus the overrides below; former states and
aggregates (World, Africa, USSR, Sudan (former), ...) are dropped.

Usage: ``pixi run python -I experiments/drought_output/data.py``
Output: data/processed/drought_output/{country_year.parquet, harveststat_bfa_zmb.parquet}, results/2026-12-09-drought-output/coverage.csv
"""

import json
import re
import unicodedata
import zipfile

from pathlib import Path

import polars as pl

from climate_risk.data_functions.emdat_processing import load_emdat_events

FAO = Path("data/raw/faostat")
OUT = Path("data/processed/drought_output")
RESULTS = Path("results/2026-12-09-drought-output")
WB_AGRI = Path("data/raw/worldbank_agri/NV.AGR.TOTL.KD.json")
HARVEST = Path("data/raw/harveststat/hvstat_africa_data_v1.2.csv")
USD_2025_OVER_2015 = 100.0 / 73.6208
TLU = {"Cattle": 0.70, "Sheep": 0.10, "Goats": 0.10, "Camels": 1.00}
CASES = ["MAR", "ZMB", "IND", "BFA", "LAO", "NPL", "CRI"]
OVERRIDES = {
    "turkiye": "TUR",
    "viet nam": "VNM",
    "russian federation": "RUS",
    "iran (islamic republic of)": "IRN",
    "bolivia (plurinational state of)": "BOL",
    "venezuela (bolivarian republic of)": "VEN",
    "united republic of tanzania": "TZA",
    "republic of korea": "KOR",
    "democratic people's republic of korea": "PRK",
    "cote d'ivoire": "CIV",
    "congo": "COG",
    "democratic republic of the congo": "COD",
    "lao people's democratic republic": "LAO",
    "syrian arab republic": "SYR",
    "egypt": "EGY",
    "gambia": "GMB",
    "yemen": "YEM",
    "kyrgyzstan": "KGZ",
    "slovakia": "SVK",
    "czechia": "CZE",
    "netherlands (kingdom of the)": "NLD",
    "united kingdom of great britain and northern ireland": "GBR",
    "united states of america": "USA",
    "republic of moldova": "MDA",
    "micronesia (federated states of)": "FSM",
    "saint kitts and nevis": "KNA",
    "saint lucia": "LCA",
    "saint vincent and the grenadines": "VCT",
    "bahamas": "BHS",
    "china": "CHN",
    "china; hong kong sar": "HKG",
    "china; macao sar": "MAC",
    "china; mainland": "CHN",
    "brunei darussalam": "BRN",
    "cabo verde": "CPV",
    "eswatini": "SWZ",
    "north macedonia": "MKD",
    "myanmar": "MMR",
    "state of palestine": "PSE",
    "serbia": "SRB",
    "sudan": "SDN",
    "south sudan": "SSD",
    "ethiopia": "ETH",
    "france": "FRA",
    "netherlands": "NLD",
    "kuwait": "KWT",
    "curacao": "CUW",
    "sao tome and principe": "STP",
    "timor-leste": "TLS",
}


def norm(name: str) -> str:
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", text.replace("&", "and")).strip()


def country_map() -> dict[str, str]:
    """Normalised country name -> ISO3 for the World Bank's real countries plus FAOSTAT-specific spellings."""
    rows = json.loads(WB_AGRI.read_text())[1]
    real = set(pl.read_parquet("data/world_bank.parquet")["country_code"].unique())
    names = {norm(r["country"]["value"]): r["countryiso3code"] for r in rows if r["countryiso3code"] in real}
    return {**names, **OVERRIDES}


def cpi_2025_over_2014_16() -> float:
    events = load_emdat_events(Path("data")).filter(pl.col("CPI").is_not_null())
    table = events.with_columns(pl.col("date").dt.year().alias("year")).group_by("year").agg(pl.col("CPI").first())
    return 100.0 / float(table.filter(pl.col("year").is_between(2014, 2016))["CPI"].mean())


def read_fao(name: str, items: list[str], element: str) -> pl.DataFrame:
    stem = f"{name}_E_All_Data_(Normalized)"
    with zipfile.ZipFile(FAO / f"{stem}.zip") as bundle:
        frame = pl.read_csv(bundle.read(f"{stem}.csv"), encoding="utf8-lossy", infer_schema_length=50000)
    mapping = country_map()
    frame = frame.filter(pl.col("Item").is_in(items), pl.col("Element").str.contains(element, literal=True))
    frame = frame.with_columns(
        pl.col("Area").map_elements(lambda a: mapping.get(norm(a)), return_dtype=pl.Utf8).alias("ISO")
    )
    frame = frame.filter(pl.col("ISO").is_not_null())
    # FAOSTAT lists both "China" (with Hong Kong, Macao and Taiwan) and "China; mainland": keep mainland.
    if "China; mainland" in frame["Area"].unique().to_list():
        frame = frame.filter(pl.col("Area") != "China")
    duplicated = (
        frame.group_by("ISO", "Item", "Year").agg(pl.col("Area").unique()).filter(pl.col("Area").list.len() > 1)
    )
    assert duplicated.height == 0, duplicated.head()
    return frame


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    factor = cpi_2025_over_2014_16()

    value = read_fao("Value_of_Production", ["Agriculture", "Crops", "Livestock"], "constant 2014-2016 thousand US$")
    assert value["Unit"].unique().to_list() == ["1000 USD"], value["Unit"].unique()
    assert value.group_by("ISO", "Item", "Year").len()["len"].max() == 1, "two FAOSTAT areas map to one ISO3"
    value = value.with_columns((pl.col("Value") * 1000.0 * factor).alias("v"))
    value = value.pivot(on="Item", index=["ISO", "Year"], values="v").rename(
        {
            "Year": "year",
            "Agriculture": "fao_agriculture_usd2025",
            "Crops": "fao_crops_usd2025",
            "Livestock": "fao_livestock_usd2025",
        }
    )

    stocks = read_fao("Production_Crops_Livestock", list(TLU), "Stocks")
    heads = pl.when(pl.col("Unit") == "1000 An").then(pl.col("Value") * 1000.0).otherwise(pl.col("Value"))
    assert set(stocks["Unit"].unique().to_list()) <= {"An", "1000 An"}, stocks["Unit"].unique()
    stocks = stocks.with_columns(heads.alias("heads"), pl.col("Item").replace_strict(TLU).alias("w"))
    animals = stocks.pivot(on="Item", index=["ISO", "Year"], values="heads").rename({"Year": "year"})
    animals = animals.rename({k: f"heads_{k.lower()}" for k in TLU if k in animals.columns})
    units = (
        stocks.group_by("ISO", "Year")
        .agg((pl.col("heads") * pl.col("w")).sum().alias("livestock_units"))
        .rename({"Year": "year"})
    )

    wb = pl.DataFrame(
        [
            {"ISO": r["countryiso3code"], "year": int(r["date"]), "agri_va_usd2025": r["value"] * USD_2025_OVER_2015}
            for r in json.loads(WB_AGRI.read_text())[1]
            if r["value"] is not None and r["countryiso3code"]
        ]
    )
    gdp = pl.read_parquet("data/world_bank.parquet").select(
        pl.col("country_code").alias("ISO"), "year", (pl.col("real_gdp") * USD_2025_OVER_2015).alias("gdp_usd2025")
    )
    table = (
        value.join(units, on=["ISO", "year"], how="full", coalesce=True)
        .join(animals, on=["ISO", "year"], how="full", coalesce=True)
        .join(wb, on=["ISO", "year"], how="full", coalesce=True)
        .join(gdp, on=["ISO", "year"], how="full", coalesce=True)
        .filter(pl.col("ISO").is_in(gdp["ISO"].unique().implode()), pl.col("year").is_between(1961, 2025))
        .with_columns((pl.col("agri_va_usd2025") / pl.col("gdp_usd2025")).alias("agri_share_gdp"))
        .sort("ISO", "year")
    )
    table.write_parquet(OUT / "country_year.parquet")

    harvest = pl.read_csv(HARVEST, infer_schema_length=50000, encoding="utf8-lossy").filter(
        pl.col("country").is_in(["Burkina Faso", "Zambia"])
    )
    harvest.with_columns(
        pl.col("country").replace_strict({"Burkina Faso": "BFA", "Zambia": "ZMB"}).alias("ISO")
    ).write_parquet(OUT / "harveststat_bfa_zmb.parquet")

    series = [
        "fao_agriculture_usd2025",
        "fao_crops_usd2025",
        "fao_livestock_usd2025",
        "agri_va_usd2025",
        "livestock_units",
        "gdp_usd2025",
    ]
    window = table.filter(pl.col("year").is_between(1981, 2024))
    coverage = (
        window.group_by("ISO")
        .agg(
            [pl.col(s).drop_nulls().len().alias(s.replace("_usd2025", "")) for s in series]
            + [
                pl.col("year").filter(pl.col("agri_va_usd2025").is_not_null()).min().alias("va_first"),
                pl.col("year").filter(pl.col("agri_va_usd2025").is_not_null()).max().alias("va_last"),
            ]
        )
        .sort("ISO")
    )
    coverage.write_csv(RESULTS / "coverage.csv")
    pl.Config.set_tbl_rows(20)
    pl.Config.set_tbl_cols(12)
    print(
        "countries in table:",
        table["ISO"].n_unique(),
        "| with all of agriculture value, agri VA and livestock units for 30+ years of 1981-2024:",
        coverage.filter(
            (pl.col("fao_agriculture") >= 30) & (pl.col("agri_va") >= 30) & (pl.col("livestock_units") >= 30)
        ).height,
    )
    print(coverage.filter(pl.col("ISO").is_in(CASES)))
    print(
        table.filter(pl.col("ISO").is_in(CASES), pl.col("year").is_in([2016, 2022, 2024]))
        .select(
            "ISO",
            "year",
            pl.col("fao_agriculture_usd2025") / 1e9,
            pl.col("agri_va_usd2025") / 1e9,
            pl.col("gdp_usd2025") / 1e9,
            "agri_share_gdp",
            pl.col("livestock_units") / 1e6,
        )
        .sort("ISO", "year")
    )
    unmatched = read_unmatched()
    print("FAOSTAT areas without ISO3 (aggregates and former states):", len(unmatched), unmatched[:12])


def read_unmatched() -> list[str]:
    stem = "Value_of_Production_E_All_Data_(Normalized)"
    with zipfile.ZipFile(FAO / f"{stem}.zip") as bundle:
        areas = pl.read_csv(bundle.read("Value_of_Production_E_AreaCodes.csv"), encoding="utf8-lossy")["Area"].to_list()
    mapping = country_map()
    return [a for a in areas if norm(a) not in mapping]


if __name__ == "__main__":
    main()
