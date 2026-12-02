"""
Side-by-side future loss tables, old model against new, for India, Morocco and Laos.

Old: published specification, its own trend forecast (one path). New: SSP2-4.5 and SSP5-8.5 paths.
Yearly loss exceeded once in 10, 50, 100 and 200 years, for today (2023) and 2030, 2035, 2040, 2050; median with the 89%
band over posterior draws (the new model's band also holds climate-model spread). Constant 2025 US$.

Writes into ``results/2026-12-02-model-comparison/``: ``side_by_side.csv`` (everything), ``side_by_side.xlsx`` (one sheet
per country), and ``tables.md`` (the tables shown in the summary).
Usage: ``pixi run python experiments/comparison/tables.py``
"""

from pathlib import Path

import openpyxl
import polars as pl

from openpyxl.styles import Alignment, Font

OUT = Path("results/2026-12-02-model-comparison")
DEFLATOR = 100.0 / 73.6208
AREAS = {"LAO": ("Laos", "million", 1e6), "IND": ("India", "billion", 1e9), "MAR": ("Morocco", "million", 1e6)}
PERIODS = (10, 50, 100, 200)
YEARS = (2023, 2030, 2035, 2040, 2050)
# Label shown, and the name of the rows in the long table.
MODELS = [
    ("Old model", "Old model"),
    ("New model, SSP2-4.5", "New model, SSP2"),
    ("New model, SSP5-8.5", "New model, SSP5"),
]


def number(value: float) -> str:
    if value == 0:
        return "0"
    if value < 0.05:
        return "<0.05"
    if value < 10:
        return f"{value:.1f}"
    return f"{value:,.0f}"


def long_table() -> pl.DataFrame:
    new = pl.read_csv(OUT / "new_curves.csv").with_columns(
        model=pl.when(pl.col("ssp").is_null()).then(pl.lit("today")).otherwise(pl.format("SSP{}", pl.col("ssp")))
    )
    rows = []
    for iso in AREAS:
        old = pl.read_csv(OUT / f"old_curves_{iso}.csv")
        for r in old.iter_rows(named=True):
            gdp = r["population_millions"] * 1e6 * r["gdp_per_capita"] * DEFLATOR
            rows.append(
                {
                    "area": iso,
                    "model": "Old model",
                    "year": r["year"],
                    "quantity": r["quantity"],
                    **{k: r[k] for k in ("median_usd2025", "lb_usd2025", "ub_usd2025", "predictive_usd2025")},
                    "gdp_usd2025": gdp,
                }
            )
        for r in new.filter(pl.col("area") == iso).iter_rows(named=True):
            name = "New model, today" if r["ssp"] is None else f"New model, SSP{r['ssp']}"
            rows.append(
                {
                    "area": iso,
                    "model": name,
                    "year": r["year"],
                    "quantity": r["quantity"],
                    **{k: r[k] for k in ("median_usd2025", "lb_usd2025", "ub_usd2025", "predictive_usd2025")},
                    "gdp_usd2025": r["gdp_usd2025"],
                }
            )
    table = pl.DataFrame(rows).with_columns(
        median_pct_gdp=pl.col("median_usd2025") / pl.col("gdp_usd2025") * 100,
        ub_pct_gdp=pl.col("ub_usd2025") / pl.col("gdp_usd2025") * 100,
        lb_pct_gdp=pl.col("lb_usd2025") / pl.col("gdp_usd2025") * 100,
    )
    return table


def cell(table: pl.DataFrame, iso: str, model: str, year: int, period: int, scale: float, band: bool) -> str:
    row = table.filter(
        pl.col("area") == iso,
        pl.col("model") == model,
        pl.col("year") == year,
        pl.col("quantity") == f"once_in_{period}",
    )
    if row.is_empty():
        return ""
    r = row.row(0, named=True)
    text = number(r["median_usd2025"] / scale)
    return f"{text} ({number(r['lb_usd2025'] / scale)}-{number(r['ub_usd2025'] / scale)})" if band else text


def source_model(model: str, year: int) -> str:
    """The new model's 2023 row is its 'today' row, the same for both pathways."""
    return "New model, today" if model.startswith("New") and year == 2023 else model


def main() -> None:
    table = long_table()
    table.write_csv(OUT / "side_by_side.csv", float_precision=5)
    markdown = []
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for iso, (name, unit, scale) in AREAS.items():
        header = ["Year", *[f"{m} {p}-yr" for m, _ in MODELS for p in PERIODS]]
        sheet = workbook.create_sheet(name)
        sheet.append([f"{name}: yearly loss exceeded once in N years, {unit} US$ (2025 prices); median (89% band)"])
        sheet.append(
            [
                "Old model = published setup with its own trend forecast (one path). New model = current setup on SSP paths. 2023 = today."
            ]
        )
        sheet.append(header)
        markdown += [
            f"### {name}, {unit} US$ (median)",
            "",
            "| Year | " + " | ".join(f"{m}: {p}-yr" for m, _ in MODELS for p in PERIODS) + " |",
            "|---" * (1 + len(MODELS) * len(PERIODS)) + "|",
        ]
        for year in YEARS:
            medians = [str(year if year != 2023 else "today (2023)")]
            full = [year]
            for _, model in MODELS:
                for period in PERIODS:
                    use = source_model(model, year)
                    medians.append(cell(table, iso, use, year, period, scale, False))
                    full.append(cell(table, iso, use, year, period, scale, True))
            markdown.append("| " + " | ".join(medians) + " |")
            sheet.append(full)
        markdown.append("")
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = 18
        sheet["A1"].font = Font(bold=True)
        for cell_ in sheet[3]:
            cell_.font = Font(bold=True)
            cell_.alignment = Alignment(wrap_text=True)
    workbook.save(OUT / "side_by_side.xlsx")
    (OUT / "tables.md").write_text("\n".join(markdown))
    print("\n".join(markdown))


if __name__ == "__main__":
    main()
