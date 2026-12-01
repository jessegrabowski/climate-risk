"""
Official SSP country paths of population and GDP per capita, and the year each pathway's climate models reach a warming.

Source: "SSP Basic Elements", release 3.2 (May 2025), IIASA; population by IIASA-WiC (KC et al.), GDP per capita (PPP)
by OECD ENV-Growth 2025. Download (no login): ``URL`` below, to ``data/raw/ssp/``. The licence restricts
redistribution of substantial parts of the data, so neither the file nor the tables cut from it go into git.

Only growth is used: value in the path year over the value in 2023, interpolated linearly between the five-year points
(2020 from the historical reference, 2025 on from the scenario).
"""

from itertools import pairwise
from pathlib import Path

import geopandas as gpd
import numpy as np
import openpyxl
import polars as pl

CACHE = Path("data")
URL = "https://files.ece.iiasa.ac.at/ssp/downloads/ssp_basic_drivers_release_3.2_full.xlsx"
RAW = CACHE / "raw" / "ssp" / "ssp_basic_drivers_release_3.2_full.xlsx"
TABLE = CACHE / "processed" / "scenarios" / "ssp_3_2_paths_all.parquet"
BOUNDARIES = CACHE / "processed" / "covariates" / "global" / "boundaries_country.gpkg"
EMULATOR = Path("results/2026-11-27b-emulator")
NOW = 2023
SCENARIOS = ["SSP1", "SSP2", "SSP3", "SSP5"]
MID_YEARS = (2005, 2050, 2090)
SERIES = {
    ("IIASA-WiC POP 2025", "Population", "million"): "population",
    ("OECD ENV-Growth 2025", "GDP|PPP [per capita]", "USD_2017/yr"): "gdp_per_capita",
}
NAMES = {
    "BFA": "Burkina Faso",
    "CRI": "Costa Rica",
    "IDN": "Indonesia",
    "KHM": "Cambodia",
    "LAO": "Laos",
    "MAR": "Morocco",
    "MMR": "Myanmar",
    "MYS": "Malaysia",
    "NPL": "Nepal",
    "PHL": "Philippines",
    "THA": "Thailand",
    "TLS": "Timor-Leste",
    "VNM": "Viet Nam",
    "ZMB": "Zambia",
}
# Where the database spells a country differently from the boundary file.
OTHER_NAMES = {
    "BRN": "Brunei Darussalam",
    "COG": "Congo",
    "MEX": "Mexico",
    "RUS": "Russian Federation",
    "STP": "Sao Tome and Principe",
    "SWZ": "Eswatini",
    "VIR": "United States Virgin Islands",
}


def country_names() -> dict[str, str]:
    """The database's name of each country, by ISO3: the boundary file's names, corrected where they differ."""
    boundaries = gpd.read_file(BOUNDARIES, ignore_geometry=True)
    names = dict(zip(boundaries["GID_0"], boundaries["NAME_0"], strict=True))
    return names | OTHER_NAMES | NAMES


def read_table() -> pl.DataFrame:
    """ISO, scenario, quantity, year, value for every country matched by name; cached, rebuilt if the download is newer."""
    if TABLE.exists() and TABLE.stat().st_mtime > RAW.stat().st_mtime:
        return pl.read_parquet(TABLE)
    sheet = openpyxl.load_workbook(RAW, read_only=True)["data"]
    cells = sheet.iter_rows(values_only=True)
    years = [(k, int(h)) for k, h in enumerate(next(cells)) if k >= 5]
    isos = {name: iso for iso, name in country_names().items()}
    rows = []
    for row in cells:
        model, scenario, region, variable, unit = row[:5]
        quantity = SERIES.get((model, variable, unit))
        if quantity is None or region not in isos:
            continue
        rows += [
            {"ISO": isos[region], "scenario": scenario, "quantity": quantity, "year": y, "value": float(row[k])}
            for k, y in years
            if row[k] is not None
        ]
    table = pl.DataFrame(rows)
    wanted = table.filter(pl.col("ISO").is_in(list(NAMES)), pl.col("scenario").is_in(SCENARIOS))
    found = wanted.select("ISO", "scenario", "quantity").unique().height
    if found != len(NAMES) * len(SCENARIOS) * len(SERIES):
        raise ValueError(
            f"expected {len(NAMES) * len(SCENARIOS) * len(SERIES)} series of the study countries, found {found}"
        )
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(TABLE)
    return table


def growth(table: pl.DataFrame, iso: str, scenario: str, quantity: str, year: int) -> float:
    """The path's value in ``year`` over its value in 2023."""
    mine = table.filter(pl.col("ISO") == iso, pl.col("quantity") == quantity)
    past = mine.filter(pl.col("scenario") == "Historical Reference", pl.col("year") <= 2020)
    ahead = mine.filter(pl.col("scenario") == scenario, pl.col("year") >= 2025)
    series = pl.concat([past, ahead]).sort("year")
    known, values = series["year"].to_numpy(), series["value"].to_numpy()
    if not (2020 in known and 2025 in known and known.min() <= year <= known.max()):
        raise ValueError(f"{iso} {scenario} {quantity}: no values around 2023 or {year}")
    return float(np.interp(year, known, values) / np.interp(NOW, known, values))


def crossing_years(level: float, scenario: str) -> pl.DataFrame:
    """
    Per CMIP6 model, the year its warming reaches ``level`` degrees above 1850-1900, from ``warming_by_model.csv``.

    That file (and the downloaded temperature series) covers only 1995-2014, 2041-2060 and 2081-2100, so warming is
    taken as linear between the three mid-years 2005, 2050 and 2090. A model below the level in 2081-2100 has no year.
    """
    offset = pl.read_csv(EMULATOR / "baselines.csv")["warming_1995_2014"][0]
    models = pl.read_csv(EMULATOR / "warming_by_model.csv").filter(pl.col("scenario") == scenario)
    rows = []
    for model in sorted(models["model"].unique()):
        windows = dict(models.filter(pl.col("model") == model).select("window", "warming").iter_rows())
        known = [offset, offset + windows["2041-2060"], offset + windows["2081-2100"]]
        reached = None
        for (first, low), (last, high) in pairwise(zip(MID_YEARS, known, strict=True)):
            if high >= level:
                reached = first + (level - low) / (high - low) * (last - first)
                break
        rows.append(
            {
                "level": level,
                "scenario": scenario,
                "model": model,
                "warming_2005": known[0],
                "warming_2050": known[1],
                "warming_2090": known[2],
                "year": reached,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)
