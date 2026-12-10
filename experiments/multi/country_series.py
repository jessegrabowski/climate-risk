"""
One country, three series (priced damage, deaths, people affected): fit against EM-DAT year by year, projection to 2055, and loss curves.

Graph 1: EM-DAT recorded value each year against the model's yearly distribution (50/75/90% ranges, median, mean) given that year's own
observed weather, population, income and recording effect; right of 2023 the observed weather years moved to each year's climate (CMIP6 delta
method), population and income along the SSP, recording held at 2023, pooled over weather years and posterior draws (central shaded; median and mean
of the lower and higher cases). Population and income follow the middle-of-the-road path (SSP2) in all three cases; the SSP only sets the climate:
lower = SSP1, central = SSP2, higher = SSP5. Graph 2 and table: return-period curves for today (2023 conditions) and 2026, 2030, 2045, 2055.
Damage in billion 2025 US$; deaths in persons; affected people in persons (per-million value x population of the year).

Usage: ``pixi run python experiments/multi/country_series.py ISO [damage deaths affected]``
"""

import sys

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
for sub in ("fiscal", "scenarios", "main_spec", "people"):
    sys.path.insert(0, str(HERE.parent / sub))

import curves
import india as people  # experiments/people/india.py: PeopleDamage and population_millions
import people_model as m

from curves import economy, scenarios, ssp_paths
from scipy.special import expit

U = curves.tail.unpriced
OUT = Path("results/2026-12-08-multi")
LAST, QS, N = 2055, [0.05, 0.125, 0.25, 0.5, 0.75, 0.875, 0.95], 2000
YEARS, SSPS, LEVELS = (2026, 2030, 2045, 2055), (1, 2, 5), (10, 50, 100, 250, 500)
ECON = 2  # population and income follow the middle-of-the-road path (SSP2) in every case; the SSP only sets the climate
CASE_NAME = {1: "Lower warming", 2: "Central", 5: "Higher warming"}
SLATE, INK, GREY = "#5f7390", "#0b0b0b", "#8a8985"  # slate: the fitted past
CASE_COLOURS = {1: "#2a9d8f", 2: "#e9a23b", 5: "#d64933"}  # cool to warm
CENTRAL = CASE_COLOURS[2]
SERIES = {
    "damage": {
        "label": "priced loss, billion 2025 US$ per year",
        "record": "Total_Damage_Adjusted_hydro",
        "linthresh": 0.01,
        "centre": None,
    },
    "deaths": {"label": "deaths per year", "record": "deaths_hydro", "linthresh": 10},
    "affected": {"label": "people affected per year", "record": "affected_hydro", "linthresh": 1e4},
}
DAMAGE_FITS = (Path("data/idata/spec-v2/size_skewed_by_size_all.nc"), Path("data/idata/main_spec/all_occurrence_b.nc"))


def case_labels() -> dict[int, str]:
    """ "Lower warming (+1.9 C by 2055)" etc.: global warming above pre-industrial in the 20-year window around 2055, median climate model."""
    return {k: f"{CASE_NAME[k]} (+{curves.climate_years.case_for(LAST, k)['warming']:.1f} °C by {LAST})" for k in SSPS}


def fmt(x: float, series: str) -> str:
    if series == "damage":
        return f"{x:,.2f}"
    return f"{x / 1e6:,.1f}m" if x >= 1e6 else f"{x:,.0f}"


class Series:
    """Fits, the unit conversions and the distribution of one series."""

    def __init__(self, name: str, c: curves.Curves, panel: pl.DataFrame) -> None:
        import arviz as az

        self.name, self.c, self.panel = name, c, panel
        if name == "damage":
            size_path, chance_path = DAMAGE_FITS
            self.centre, self.span, self.skewed = curves.tail.CENTRE, curves.tail.SPAN, True
        else:
            size_path, chance_path = m.FITS / f"{name}_size.nc", m.FITS / f"{name}_chance_b.nc"
            self.centre, self.span, self.skewed = (
                m.CONFIG[name]["centre"],
                m.CONFIG[name]["span"],
                m.CONFIG[name]["skewed"],
            )
            c.damage = people.PeopleDamage(name, c.panel)
        self.size, self.chance = az.from_netcdf(size_path), az.from_netcdf(chance_path)
        self.keep = np.linspace(0, 8000 - 1, N).astype(int)

    def unit(self, iso: str, year: int | None, ssp: int | None) -> float:
        """Factor from the model's units (thousand US$, persons, persons per million) to the reported unit."""
        if self.name == "damage":
            return 1e-6
        return people.population_millions(self.c, year, ECON, iso) if self.name == "affected" else 1.0

    def past_parts(self, iso: str) -> tuple[dict, pl.DataFrame]:
        rows = self.panel.filter(pl.col("ISO") == iso).sort("year")
        k = self.keep
        mu = np.maximum(np.logaddexp(0.0, U.linear(self.size, rows, self.panel)[k]), scenarios.MIN_MU)
        s, slope = U.draws_of(self.size, "sigma")[k][:, None], U.draws_of(self.size, "spread_slope")[k][:, None]
        spread = s * np.exp(slope * (np.clip(mu, *self.span) - self.centre))
        alpha = U.draws_of(self.size, "skew")[k][:, None] if self.skewed else np.zeros((len(k), 1))
        return {
            "p": expit(U.linear(self.chance, rows, self.panel)[k]),
            "mu": mu,
            "spread": spread,
            "alpha": alpha,
        }, rows


def simulate(parts: dict, rng: np.random.Generator) -> np.ndarray:
    p, mu, spread = parts["p"], parts["mu"], parts["spread"]
    alpha = np.broadcast_to(parts["alpha"], mu.shape)
    delta = alpha / np.sqrt(1 + alpha**2)
    z = delta * np.abs(rng.standard_normal(mu.shape)) + np.sqrt(1 - delta**2) * rng.standard_normal(mu.shape)
    return (rng.random(mu.shape) < p) * np.exp(mu + spread * z)


def past(s: Series, iso: str) -> pl.DataFrame:
    parts, rows = s.past_parts(iso)
    sims = simulate(parts, np.random.default_rng(7))
    pop = rows["population"].to_numpy()
    scale = (1e-6 if s.name == "damage" else 1.0) * (pop if s.name == "affected" else 1.0)
    sims = sims * scale
    rec = rows[SERIES[s.name]["record"]].fill_null(0).to_numpy() * (1e-6 if s.name == "damage" else 1.0)
    q = np.quantile(sims, QS, axis=0)
    # mean of a draw's year: the exact expectation, averaged over draws
    mean = (parts["p"] * curves.tail.expected_size(parts)).mean(axis=0) * scale
    return pl.DataFrame(
        {"year": rows["year"].to_numpy(), "recorded": rec, "mean": mean}
        | {f"q{int(100 * a)}": q[k] for k, a in enumerate(QS)}
    )


def future(s: Series, iso: str) -> pl.DataFrame:
    c, rng = s.c, np.random.default_rng(11)
    _, base, _ = c.observed(iso)
    rows = []
    for year in [None, *range(2024, LAST + 1)]:
        for ssp in SSPS if year else (None,):
            if year is None:
                columns = base
            else:
                case, picked, ratios = c.climate(year, ssp)
                warm = scenarios.shift_weather(case, iso, base, picked, ratios, "central", 0.0)[0]
                columns = economy.moved(
                    warm,
                    ssp_paths.growth(c.paths, iso, f"SSP{ECON}", "population", year),
                    ssp_paths.growth(c.paths, iso, f"SSP{ECON}", "gdp_per_capita", year),
                )
            parts = c.damage(iso, columns)
            sims = simulate(parts, rng)
            unit = s.unit(iso, year, ssp)
            q = np.quantile(sims.ravel(), QS) * unit
            mean = float((parts["p"] * curves.tail.expected_size(parts)).mean()) * unit
            rows.append(
                {"year": year or 2023, "ssp": ssp or 0, "mean": mean}
                | {f"q{int(100 * a)}": q[k] for k, a in enumerate(QS)}
            )
    return pl.DataFrame(rows)


def plot_yearly(p: pl.DataFrame, f: pl.DataFrame, iso: str, series: str) -> None:
    cfg = SERIES[series]
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=150)
    y = p["year"].to_numpy()
    for lo, hi, a, lab in (("q5", "q95", 0.12, "90%"), ("q12", "q87", 0.2, "75%"), ("q25", "q75", 0.3, "50%")):
        ax.fill_between(y, p[lo], p[hi], color=SLATE, alpha=a, lw=0, label=f"model, {lab} range of a year")
    ax.plot(y, p["q50"], color=SLATE, lw=1.5, label="model median")
    ax.plot(y, p["mean"], color=SLATE, lw=1, ls="--", label="model mean")
    ax.plot(y, p["recorded"], "o", color=INK, ms=4, label="EM-DAT recorded (0 = none recorded)")
    today = f.filter(pl.col("ssp") == 0)
    two = pl.concat([today, f.filter(pl.col("ssp") == 2)]).sort("year")
    fy = two["year"].to_numpy()
    for lo, hi, a in (("q5", "q95", 0.12), ("q12", "q87", 0.2), ("q25", "q75", 0.3)):
        ax.fill_between(fy, two[lo], two[hi], color=CENTRAL, alpha=a, lw=0)
    labels = case_labels()
    ax.plot(fy, two["q50"], color=CENTRAL, lw=2, label=f"{labels[2]}: median (solid), mean (dashed), ranges shaded")
    ax.plot(fy, two["mean"], color=CENTRAL, lw=1.4, ls="--")
    for ssp in (1, 5):
        t = pl.concat([today, f.filter(pl.col("ssp") == ssp)]).sort("year")
        ax.plot(t["year"], t["q50"], color=CASE_COLOURS[ssp], lw=1.4, label=f"{labels[ssp]}: median, mean (dashed)")
        ax.plot(t["year"], t["mean"], color=CASE_COLOURS[ssp], lw=1.1, ls="--")
    top = 1.5 * max(float(f["q95"].max()), float(p["q95"].max()), float(p["recorded"].max()))
    ax.axvline(2023.5, color=GREY, lw=0.8)
    ax.set_yscale("symlog", linthresh=cfg["linthresh"])
    ax.set_ylim(0, top)
    ax.set_xlim(y.min() - 2, LAST + 1)
    ax.set_ylabel(cfg["label"] + " (symlog)")
    ax.set_title(f"{iso}: {series} each year, model vs EM-DAT, and projection to {LAST}", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.text(
        0.01,
        0.005,
        "Right of 2023: observed weather years moved to the climate of each year, population and income on the same middle-of-the-road path in all three cases (central shaded), recording held at 2023;\npast: that year's own weather, population, income and recording effect. Recorded = floods, storms, wet mass movement.",
        fontsize=7,
        color=GREY,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(OUT / f"{iso.lower()}-{series}-graph1-yearly.png")
    plt.close(fig)


def curve_table(s: Series, iso: str) -> pl.DataFrame:
    rows = []
    for year, ssp in [(None, None)] + [(y, sp) for y in YEARS for sp in SSPS]:
        result, _ = s.c.curve(iso, [iso], year, ssp, ECON)
        scale = (
            1e-9
            if s.name == "damage"
            else 1e-3 * (people.population_millions(s.c, year, ECON, iso) if s.name == "affected" else 1.0)
        )
        for r in result:
            for k in [k for k in r if k.endswith("_usd2025")]:
                r[k.replace("_usd2025", "")] = r.pop(k) * scale
            for k in [k for k in r if k.endswith("_pct_gdp") or k == "gdp_usd2025"]:
                del r[k]
            r["series"], r["iso"] = s.name, iso
        rows += result
    return pl.DataFrame(rows, infer_schema_length=None)


def get(t: pl.DataFrame, q: str, year: int, ssp: int, col: str = "headline") -> float:
    t = t.filter(pl.col("quantity") == q)
    t = t.filter(pl.col("year") == 2023) if year == 2023 else t.filter(pl.col("year") == year, pl.col("ssp") == ssp)
    return float(t[col][0])


def table_md(t: pl.DataFrame, iso: str, series: str) -> str:
    cols = (2023, *YEARS)
    lines = [
        f"**{iso}, {series}** ({SERIES[series]['label']}); central headline (89% range); lower / higher warming beneath",
        "",
        "| Return period | 2023 (today) | " + " | ".join(map(str, YEARS)) + " |",
        "|---|" + "---|" * len(cols),
    ]
    f = lambda x: fmt(x, series)  # noqa: E731
    for q, name in [(f"once_in_{n}", f"{n}-year") for n in LEVELS] + [("expected", "Expected per year")]:
        cells = []
        for y in cols:
            band = (
                f" ({f(get(t, q, y, 2, 'perdraw_lb'))}-{f(get(t, q, y, 2, 'perdraw_ub'))})" if q != "expected" else ""
            )
            main = f"{f(get(t, q, y, 2))}{band}"
            cells.append(main if y == 2023 else main + "<br>" + " / ".join(f(get(t, q, y, sp)) for sp in (1, 5)))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_curves(t: pl.DataFrame, recorded: float, iso: str, series: str) -> None:
    lv = t.filter(pl.col("quantity").str.starts_with("once_in")).with_columns(
        period=pl.col("quantity").str.strip_prefix("once_in_").cast(int)
    )
    today = lv.filter(pl.col("year") == 2023).sort("period")
    fig, axes = plt.subplots(1, len(YEARS), figsize=(18, 4.8), dpi=150, sharey=True)
    for ax, y in zip(axes, YEARS, strict=True):
        ax.plot(today["period"], today["headline"], color=INK, lw=1.5, ls="--", label="today (2023)")
        two = lv.filter(pl.col("year") == y, pl.col("ssp") == 2).sort("period")
        ax.fill_between(
            two["period"],
            two["perdraw_lb"],
            two["perdraw_ub"],
            color=CENTRAL,
            alpha=0.2,
            lw=0,
            label="central 89% band",
        )
        labels = case_labels()
        for sp in SSPS:
            d = lv.filter(pl.col("year") == y, pl.col("ssp") == sp).sort("period")
            ax.plot(
                d["period"],
                d["headline"],
                "-o",
                ms=3,
                lw=1.8 if sp == 2 else 1.1,
                color=CASE_COLOURS[sp],
                label=labels[sp],
            )
        if recorded > 0:
            ax.axhline(recorded, color=INK, lw=0.8, ls=":", label=f"largest recorded year: {fmt(recorded, series)}")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=SERIES[series]["linthresh"])
        ax.set_xticks([2, 10, 50, 100, 250, 500], ["2", "10", "50", "100", "250", "500"])
        ax.minorticks_off()
        ax.set_title(str(y), loc="left")
        ax.set_xlabel("exceeded once in N years")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel(SERIES[series]["label"])
    fig.suptitle(
        f"{iso}: {series} by return period, today and going forward (three warming cases, same economy)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"{iso.lower()}-{series}-graph2-curves.png")
    plt.close(fig)


def main(iso: str, names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = m.load_panel()
    for name in names:
        c = curves.Curves([iso], spec="v2")
        s = Series(name, c, panel)
        p = past(s, iso)
        p.write_csv(OUT / f"{iso.lower()}-{name}-yearly-record-vs-model.csv", float_precision=3)
        f = future(s, iso)
        f.write_csv(OUT / f"{iso.lower()}-{name}-yearly-future.csv", float_precision=3)
        plot_yearly(p, f, iso, name)
        t = curve_table(s, iso)
        t.write_csv(OUT / f"{iso.lower()}-{name}-curves.csv", float_precision=4)
        (OUT / f"{iso.lower()}-{name}-table.md").write_text(table_md(t, iso, name))
        plot_curves(t, float(p["recorded"].max()), iso, name)
        d = p.filter(pl.col("year").is_between(1990, 2023))
        out = int((d["recorded"] > d["q87"]).sum() + (d["recorded"] < d["q12"]).sum())
        print("done", iso, name, "1990-2023 outside 75%:", out, "of", d.height, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or list(SERIES))
