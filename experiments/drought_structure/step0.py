"""
Task 13c, step 0: Morocco's B3 hazard beside the recorded cereal deviations (area, yield, production; FAOSTAT "Cereals, primary").

Deviation = ln value minus the mean of the previous five years' ln values, as B3. The hazard is B3's: SPEI-6 at the main cereal's harvest
month on the area-weighted whole-country water balance, and its hinge max(0, -1 - SPEI-6).

Usage: ``pixi run python -I experiments/drought_structure/step0.py``
Output: results/2026-12-13-drought-structure/step0_morocco.csv
"""

import importlib.util

from pathlib import Path

import polars as pl

_spec = importlib.util.spec_from_file_location("b3_data", Path("experiments/drought_output/b3_data.py").resolve())
b3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b3)  # type: ignore[union-attr]
OUT = Path("results/2026-12-13-drought-structure")


def main() -> None:
    table = None
    for element, name in (("Area harvested", "area"), ("Yield", "yield"), ("Production", "prod")):
        f = b3.data.read_fao("Production_Crops_Livestock", ["Cereals, primary"], element).filter(pl.col("ISO") == "MAR")
        print(name, f["Element"].unique().to_list(), f["Unit"].unique().to_list(), f["Year"].min(), f["Year"].max())
        f = f.rename({"Year": "year", "Value": name}).select("ISO", "year", name, pl.col("Flag").alias(f"flag_{name}"))
        f = f.join(b3.trailing(f, name, f"d_{name}"), on=["ISO", "year"], how="left")
        table = f if table is None else table.join(f, on=["ISO", "year"], how="left")
    panel = pl.read_parquet(b3.PROCESSED / "b3_panel.parquet").select("ISO", "year", "s", "d", "y_cer_trail")
    out = table.join(panel, on=["ISO", "year"], how="left").filter(pl.col("year") >= 2012).sort("year")
    out.write_csv(OUT / "step0_morocco.csv")
    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=200):
        print(out)
    print(pl.read_parquet(b3.PROCESSED / "b3_seasons.parquet").filter(pl.col("ISO") == "MAR"))


if __name__ == "__main__":
    main()
