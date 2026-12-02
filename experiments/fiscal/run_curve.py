"""
``curve.csv`` and ``curve.png`` for one country or Southeast Asia, one target year and SSP, beside today's curve.

Called by ``pixi run run-country <ISO3|sea> --year <YYYY> --ssp <1|2|3|5>``, which also writes ``run.json``.
"""

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")

import curves
import matplotlib.pyplot as plt

# Million 2025 US$, the February paper's table for Laos (return_years_lao.tex): once in N years.
PAPER = {2018: {4: 3.47, 10: 52.44, 50: 581.92, 100: 1195.83}, 2055: {4: 13.53, 10: 117.28, 50: 997.77, 100: 2133.86}}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TARGET, TODAY = "#2a78d6", "#eb6834"


def plot(rows: pl.DataFrame, area: str, label: str, calibrated: bool, notes: str, path: Path) -> None:
    levels = rows.filter(pl.col("quantity") != "expected").with_columns(
        period=pl.col("quantity").str.strip_prefix("once_in_").cast(pl.Int32)
    )
    largest = max(float(levels["perdraw_ub_usd2025"].max()), 1.0)
    unit, scale = ("billion", 1e9) if largest >= 2e9 else ("million", 1e6)
    figure, axis = plt.subplots(figsize=(8, 5), dpi=160, facecolor=SURFACE)
    axis.set_facecolor(SURFACE)
    for case, colour, style, name in (
        (label, TARGET, "-", f"{label}: headline (pooled) and per-draw 89% band"),
        ("today (2023)", TODAY, "--", "today (2023): headline (pooled) and per-draw 89% band"),
    ):
        mine = levels.filter(pl.col("case") == case).sort("period")
        x = mine["period"].to_numpy()
        axis.fill_between(
            x,
            mine["perdraw_lb_usd2025"] / scale,
            mine["perdraw_ub_usd2025"] / scale,
            color=colour,
            alpha=0.16,
            linewidth=0,
        )
        axis.plot(
            x, mine["headline_usd2025"] / scale, style, color=colour, linewidth=2, marker="o", markersize=4, label=name
        )
    if area == "LAO":
        for (year, values), marker in zip(PAPER.items(), ("s", "^"), strict=True):
            axis.plot(
                list(values),
                np.array(list(values.values())) * 1e6 / scale,
                marker,
                color=INK,
                markerfacecolor="none",
                markersize=7,
                linestyle="none",
                label=f"February paper, different model: {year}",
            )
    axis.set_xscale("log")
    axis.set_xticks(curves.PERIODS, [str(p) for p in curves.PERIODS])
    axis.minorticks_off()
    axis.set_ylim(bottom=0)
    axis.set_xlabel("loss exceeded once in N years", color=MUTED)
    axis.set_ylabel(f"yearly priced loss, {unit} US$ (2025 prices)", color=MUTED)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    title = f"{'Southeast Asia' if area == 'sea' else area}: {label}"
    axis.set_title(title + ("" if calibrated else "  (NOT CALIBRATED)"), color=INK, loc="left", fontsize=12)
    figure.text(0.01, 0.01, notes, color=MUTED, fontsize=7)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def run(area: str, members: list[str], year: int, ssp: int, out: Path) -> dict:
    """Write the two files into ``out`` and return what ``run.json`` should add."""
    loaded = curves.Curves(members)
    today, _ = loaded.curve(area, members, None, None)
    ahead, info = loaded.curve(area, members, year, ssp)
    table = pl.DataFrame(today + ahead, infer_schema_length=None)
    table.write_csv(out / "curve.csv", float_precision=5)
    held = " Climate window held at 2081-2100." if info["window_held_at_2081_2100"] else ""
    notes = (
        f"Climate of {info['window']} ({info['warming']:.2f} C above 1850-1900), SSP{ssp} population and income of "
        f"{year}; recording held at 2023.{held}"
    )
    plot(table, area, info["case"], loaded.calibrated, notes, out / "curve.png")
    return {
        "year": year,
        "ssp": ssp,
        "climate": info,
        "damage_candidate": loaded.candidate,
        "calibration": "passed the step 3 rules" if loaded.calibrated else "not calibrated",
        "price_base": "constant 2025 US$",
        "recording": "held at 2023",
        "seeds": {"climate_model_pairing": 1, "region_weather_year": 5, "region_member": "[6, position]"},
    }
