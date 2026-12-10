"""
India (IND), people series: deaths and affected people, loss curves going forward with the same method as the dollar curves
(``experiments/india/run.py``): today (2023 conditions, observed weather) and 2030, 2045, 2055 under SSP1, 2, 3 and 5, delta-method weather,
population and GDP per head along the SSP, recording held at 2023. Table at 10, 50, 100, 250 and 500 years and the graph.
Affected people = (affected per million inhabitants) x population of the year (millions); deaths are persons.

Usage: ``pixi run python experiments/people/india.py deaths|affected``
"""

import sys

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
for sub in ("fiscal", "scenarios", "main_spec"):
    sys.path.insert(0, str(HERE.parent / sub))
sys.path.insert(0, str(HERE))

import curves
import economy
import people_model as m
import ssp_paths

from scipy.special import expit
from spec import DAMAGE

scenarios = curves.scenarios

ISO = "IND"
OUT = Path("results/2026-12-07-india")
YEARS, SSPS = (2030, 2045, 2055), (1, 2, 3, 5)
LEVELS = (10, 50, 100, 250, 500)
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#0b0b0b"
SSP_COLOURS = {1: "#1b9e77", 2: BLUE, 3: "#7570b3", 5: "#d95f02"}
LABEL = {"deaths": "deaths per year", "affected": "people affected per year"}


class PeopleDamage:
    """Chance and size of a recorded value from the people fits; same call as ``curves.Damage``."""

    def __init__(self, series: str, rows: pl.DataFrame) -> None:
        self.cfg = m.CONFIG[series]
        extra = ("sigma", "spread_slope", "skew") if self.cfg["skewed"] else ("sigma", "spread_slope")
        self.size = scenarios.Linear(m.FITS / f"{series}_size.nc", rows, DAMAGE, extra, year=scenarios.NOW)
        self.chance = scenarios.Linear(m.FITS / f"{series}_chance_b.nc", rows, DAMAGE, year=scenarios.NOW)

    def __call__(self, iso: str, columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        mu = np.maximum(np.logaddexp(0.0, self.size(iso, columns)), scenarios.MIN_MU)
        slope = self.size.extra["spread_slope"][:, None]
        spread = self.size.extra["sigma"][:, None] * np.exp(
            slope * (np.clip(mu, *self.cfg["span"]) - self.cfg["centre"])
        )
        alpha = self.size.extra["skew"][:, None] if self.cfg["skewed"] else np.zeros((mu.shape[0], 1))
        return {"p": expit(self.chance(iso, columns)), "mu": mu, "spread": spread, "alpha": alpha}


def population_millions(c: curves.Curves, year: int | None, ssp: int | None, iso: str = ISO) -> float:
    now = c.panel.filter(pl.col("ISO") == iso, pl.col("year") == scenarios.NOW)
    pop = float(np.exp(now[economy.POPULATION][0]))
    if year is None or year == scenarios.NOW:
        return pop
    return pop * ssp_paths.growth(c.paths, iso, f"SSP{ssp}", "population", year)


def main(series: str) -> None:
    c = curves.Curves([ISO], spec="v2")
    c.damage = PeopleDamage(series, c.panel)
    rows = []
    for year, ssp in [(None, None)] + [(y, s) for y in YEARS for s in SSPS]:
        result, _ = c.curve(ISO, [ISO], year, ssp)
        scale = 1 / 1000 * (population_millions(c, year, ssp) if series == "affected" else 1.0)
        for r in result:
            for k in [k for k in r if k.endswith("_usd2025")]:
                r[k] = r[k] * scale
            for k in [k for k in r if k.endswith("_pct_gdp") or k in ("gdp_usd2025",)]:
                del r[k]
            r["series"] = series
            r["population_millions"] = population_millions(c, year, ssp)
        rows += result
        print(
            year,
            ssp,
            {
                r["quantity"]: round(r["headline_usd2025"])
                for r in result
                if r["quantity"] in ("once_in_10", "once_in_100", "once_in_500", "expected")
            },
            flush=True,
        )
    table = pl.DataFrame(rows, infer_schema_length=None).rename(
        {k: k.replace("_usd2025", "") for k in rows[0] if k.endswith("_usd2025")}
    )
    table.write_csv(OUT / f"india-{series}-curves.csv", float_precision=4)
    peak = c.panel.join(
        m.load_panel().select("ISO", "year", "deaths_hydro", "affected_hydro"), on=["ISO", "year"], how="left"
    ).filter(pl.col("ISO") == ISO)
    recorded = float(peak["deaths_hydro" if series == "deaths" else "affected_hydro"].fill_null(0).max())
    plot(table, recorded, series)
    markdown(table, series)


def get(table: pl.DataFrame, quantity: str, year: int, ssp: int, column: str = "headline") -> float:
    t = table.filter(pl.col("quantity") == quantity)
    t = t.filter(pl.col("year") == 2023) if year == 2023 else t.filter(pl.col("year") == year, pl.col("ssp") == ssp)
    return t[column][0]


def fmt(x: float) -> str:
    return f"{x / 1e6:,.1f}m" if x >= 1e6 else f"{x:,.0f}"


def markdown(table: pl.DataFrame, series: str) -> None:
    lines = ["| Return period | 2023 (today) | 2030 | 2045 | 2055 |", "|---|---|---|---|---|"]
    for n in LEVELS:
        q = f"once_in_{n}"
        cells = [
            f"{fmt(get(table, q, 2023, 0))} ({fmt(get(table, q, 2023, 0, 'perdraw_lb'))}-{fmt(get(table, q, 2023, 0, 'perdraw_ub'))})"
        ]
        for y in YEARS:
            two = f"{fmt(get(table, q, y, 2))} ({fmt(get(table, q, y, 2, 'perdraw_lb'))}-{fmt(get(table, q, y, 2, 'perdraw_ub'))})"
            rng = " / ".join(fmt(get(table, q, y, s)) for s in SSPS)
            cells.append(f"{two}<br>SSP1/2/3/5: {rng}")
        lines.append(f"| {n}-year | " + " | ".join(cells) + " |")
    q = "expected"
    lines.append(
        "| Expected per year | "
        + " | ".join(
            [fmt(get(table, q, 2023, 0))]
            + [
                f"{fmt(get(table, q, y, 2))}<br>SSP1/2/3/5: " + " / ".join(fmt(get(table, q, y, s)) for s in SSPS)
                for y in YEARS
            ]
        )
        + " |"
    )
    (OUT / f"india-{series}-table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(table: pl.DataFrame, recorded: float, series: str) -> None:
    levels = table.filter(pl.col("quantity").str.starts_with("once_in")).with_columns(
        period=pl.col("quantity").str.strip_prefix("once_in_").cast(int)
    )
    today = levels.filter(pl.col("year") == 2023).sort("period")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150, sharey=True)
    for ax, y in zip(axes, YEARS, strict=True):
        ax.plot(today["period"], today["headline"], color=ORANGE, lw=1.5, ls="--", label="today (2023)")
        two = levels.filter(pl.col("year") == y, pl.col("ssp") == 2).sort("period")
        ax.fill_between(
            two["period"], two["perdraw_lb"], two["perdraw_ub"], color=BLUE, alpha=0.15, lw=0, label="SSP2 89% band"
        )
        for s in SSPS:
            t = levels.filter(pl.col("year") == y, pl.col("ssp") == s).sort("period")
            ax.plot(
                t["period"], t["headline"], "-o", ms=3, lw=1.8 if s == 2 else 1, color=SSP_COLOURS[s], label=f"SSP{s}"
            )
        ax.axhline(recorded, color=INK, lw=0.8, ls=":", label=f"largest recorded year (EM-DAT): {fmt(recorded)}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([2, 10, 50, 100, 250, 500], ["2", "10", "50", "100", "250", "500"])
        ax.minorticks_off()
        ax.set_title(str(y), loc="left")
        ax.set_xlabel("exceeded once in N years")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel(f"{LABEL[series]} (log)")
    fig.suptitle(
        f"India: {LABEL[series]} by return period, going forward (hydrometeorological events, spec v2)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"india-{series}-curves-future.png")
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1])
