"""
India: graph 1 as for Viet Nam. EM-DAT recorded priced loss each year against the model's yearly loss (50, 75 and 90% ranges, median,
mean), then projected to 2055 (SSP2 bands; median and mean of SSP1, 3 and 5). Billion 2025 US$.

Past: each year's own observed weather, population and income and its own recording effect (spec v2 size model, frozen chance fit).
Future: the observed weather years moved to the climate of each year (CMIP6 delta), population and income along the SSP, recording
held at 2023, pooled over weather years and posterior draws.
Usage: ``pixi run python experiments/india/yearly.py``
"""

import importlib.util
import sys

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
for sub in ("fiscal", "recovery", "prior_predictive", "scenarios", "main_spec", "record_check"):
    sys.path.insert(0, str(HERE.parent / sub))

import curves
import levels
import run_level

from curves import economy, scenarios, ssp_paths

ISO = "IND"
OUT = Path("results/2026-12-07-india")
LAST = 2055
QS = [0.05, 0.125, 0.25, 0.5, 0.75, 0.875, 0.95]
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8985"
spec = importlib.util.spec_from_file_location("record_run", HERE.parent / "record_check" / "run.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def simulate(parts: dict, rng: np.random.Generator) -> np.ndarray:
    """One simulated loss (billion US$) per element of draws x rows."""
    p, mu, spread = parts["p"], parts["mu"], parts["spread"]
    alpha = np.broadcast_to(parts["alpha"], mu.shape)
    delta = alpha / np.sqrt(1 + alpha**2)
    z = delta * np.abs(rng.standard_normal(mu.shape)) + np.sqrt(1 - delta**2) * rng.standard_normal(mu.shape)
    return (rng.random(mu.shape) < p) * np.exp(mu + spread * z) / 1e6


def past() -> pl.DataFrame:
    design, recorded, _ = levels.d.damage_design()
    size = levels.draws_from(run_level.posterior_of(rc.SIZE), design, levels.SIZE_SCALARS, rc.HISTORIES)
    chance = levels.draws_from(run_level.posterior_of(rc.CHANCE), design, (), rc.HISTORIES)
    year, iso = design.rows["year"].to_numpy(), design.rows["ISO"].to_numpy()
    rows = np.flatnonzero(iso == ISO)
    parts = levels.damage_parts(size, chance, design, rows, held=False)
    rng = np.random.default_rng(7)
    sims = np.stack(
        [
            simulate({k: (v[:, [i]] if v.shape[1] > 1 else v) for k, v in parts.items()}, rng)[:, 0]
            for i in range(len(rows))
        ],
        1,
    )
    q = np.quantile(sims, QS, axis=0)
    out = {"year": year[rows], "recorded": recorded[rows] / 1e6, "mean": sims.mean(axis=0)}
    out |= {f"q{int(100 * a)}": q[k] for k, a in enumerate(QS)}
    return pl.DataFrame(out)


def future(c: curves.Curves) -> pl.DataFrame:
    rng = np.random.default_rng(11)
    years, base, _ = c.observed(ISO)
    rows = []
    for year in [None, *range(2024, LAST + 1)]:
        for ssp in (1, 2, 3, 5) if year else (None,):
            if year is None:
                columns = base
            else:
                case, picked, ratios = c.climate(year, ssp)
                warm = scenarios.shift_weather(case, ISO, base, picked, ratios, "central", 0.0)[0]
                columns = economy.moved(
                    warm,
                    ssp_paths.growth(c.paths, ISO, f"SSP{ssp}", "population", year),
                    ssp_paths.growth(c.paths, ISO, f"SSP{ssp}", "gdp_per_capita", year),
                )
            parts = c.damage(ISO, columns)
            q = np.quantile(simulate(parts, rng).ravel(), QS)
            mean = float((parts["p"] * curves.tail.expected_size(parts)).mean() / 1e6)
            rows.append(
                {"year": year or 2023, "ssp": ssp or 0, "mean": mean}
                | {f"q{int(100 * a)}": q[k] for k, a in enumerate(QS)}
            )
            print(rows[-1]["year"], rows[-1]["ssp"], round(mean, 1), flush=True)
    return pl.DataFrame(rows)


def plot(p: pl.DataFrame, f: pl.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=150)
    y = p["year"].to_numpy()
    for lo, hi, a, lab in (("q5", "q95", 0.12, "90%"), ("q12", "q87", 0.2, "75%"), ("q25", "q75", 0.3, "50%")):
        ax.fill_between(y, p[lo], p[hi], color=BLUE, alpha=a, lw=0, label=f"model, {lab} range of a year's loss")
    ax.plot(y, p["q50"], color=BLUE, lw=1.5, label="model median")
    ax.plot(y, p["mean"], color=BLUE, lw=1, ls="--", label="model mean")
    ax.plot(y, p["recorded"], "o", color=ORANGE, ms=4, label="EM-DAT recorded (priced losses)")
    today = f.filter(pl.col("ssp") == 0)
    two = pl.concat([today, f.filter(pl.col("ssp") == 2)]).sort("year")
    fy = two["year"].to_numpy()
    for lo, hi, a in (("q5", "q95", 0.12), ("q12", "q87", 0.2), ("q25", "q75", 0.3)):
        ax.fill_between(fy, two[lo], two[hi], color=BLUE, alpha=a, lw=0)
    ax.plot(fy, two["q50"], color=BLUE, lw=1.5)
    ax.plot(fy, two["mean"], color=BLUE, lw=1, ls="--")
    for ssp, colour in ((1, "#1b9e77"), (3, "#7570b3"), (5, "#d95f02")):
        t = pl.concat([today, f.filter(pl.col("ssp") == ssp)]).sort("year")
        ax.plot(t["year"], t["q50"], color=colour, lw=1.2, label=f"SSP{ssp} median (solid), mean (dashed)")
        ax.plot(t["year"], t["mean"], color=colour, lw=1, ls="--")
    ax.axvline(2023.5, color=GREY, lw=0.8)
    ax.text(
        2024,
        0.9 * ax.get_ylim()[1] if False else 400,
        "projection (SSP2 bands; thin lines:\nmedian and mean, other SSPs)",
        fontsize=7,
        color=GREY,
        va="top",
    )
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylim(0, 500)
    ax.set_xlim(p["year"].min() - 2, LAST + 1)
    ax.set_ylabel("billion 2025 US$ per year (symlog)")
    ax.set_title(
        "India: model loss each year (that year's weather, population, income) vs EM-DAT, and projection",
        loc="left",
        fontsize=11,
    )
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(
        0.01,
        0.005,
        "Right of 2023: observed weather years moved to the climate of each year, population and income along SSP2, recording held at 2023; pooled over\nweather years. Past: recording effect of each year as fitted; recorded = floods, storms, wet mass movement with a priced loss; 0 = no priced loss.",
        fontsize=7,
        color=GREY,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(OUT / "india-graph1-yearly.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    p = past()
    p.write_csv(OUT / "india-yearly-record-vs-model.csv", float_precision=3)
    f = future(curves.Curves([ISO], spec="v2"))
    f.write_csv(OUT / "india-yearly-future.csv", float_precision=3)
    plot(p, f)
    d = p.filter(pl.col("year").is_between(1990, 2023))
    above, below = (d["recorded"] > d["q87"]).sum(), (d["recorded"] < d["q12"]).sum()
    print("1990-2023 outside 75%:", above + below, "of", d.height, "above", above, "below", below)
