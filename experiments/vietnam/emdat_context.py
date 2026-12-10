"""
Task 7 Dec b: the chapter's recorded context recomputed from our own EM-DAT copy (data/emdat.xlsx), Viet Nam.

Reported: floods and storms per year in the 1990s; mean annual recorded damage (Total Damage, Adjusted, '000 US$ in 2025 prices)
for 1980-94 and since 2010, with each year without a recorded damage counted as zero; the same for the model's own target
(hydrological disasters in the panel: floods, wet mass movements, ...), for comparison.
"""

import sys

from pathlib import Path

import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "main_spec"))

from spec import build_panel

OUT = Path("results/2026-12-07-vietnam")
DAMAGE = "Total Damage, Adjusted ('000 US$)"


def main() -> pl.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_excel("data/emdat.xlsx", sheet_name="EM-DAT Data")
    v = raw[raw["ISO"] == "VNM"]
    last = int(v["Start Year"].max())
    rows = []

    def block(label: str, types: list[str] | None):
        part = v if types is None else v[v["Disaster Type"].isin(types)]
        per = part.groupby("Start Year").agg(n=("DisNo.", "count"), loss=(DAMAGE, "sum"))
        years = pd.RangeIndex(1980, last + 1)
        per = per.reindex(years, fill_value=0)

        def mean(a, b, col):
            return float(per.loc[a:b, col].mean())

        for window, (a, b) in {
            "1990-99": (1990, 1999),
            "1980-94": (1980, 1994),
            "2010-last": (2010, last),
            "2014-23": (2014, 2023),
            "1981-2023": (1981, 2023),
        }.items():
            rows.append(
                {
                    "set": label,
                    "window": window,
                    "events_per_year": mean(a, b, "n"),
                    "recorded_loss_musd_per_year": mean(a, b, "loss") / 1000,
                    "years_with_loss": int((per.loc[a:b, "loss"] > 0).sum()),
                    "years": b - a + 1,
                }
            )

    block("Flood + Storm", ["Flood", "Storm"])
    block("Flood + Storm + Mass movement (wet)", ["Flood", "Storm", "Mass movement (wet)"])
    block("all disaster types", None)
    table = pl.DataFrame(rows)
    panel = build_panel().filter(pl.col("ISO") == "VNM")
    hydro = panel.select("year", "hydrological_disasters")
    table = table.with_columns(last_year=pl.lit(last))
    print(table)
    print("panel VNM years", panel["year"].min(), panel["year"].max(), panel.height)
    print(
        "model target (hydrological_disasters) mean 1990-99:",
        hydro.filter(pl.col("year").is_between(1990, 1999))["hydrological_disasters"].mean(),
    )
    print(sorted(v["Disaster Type"].unique()))
    table.write_csv(OUT / "emdat_context.csv", float_precision=3)
    return table


if __name__ == "__main__":
    main()
