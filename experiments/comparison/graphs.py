"""
The comparison graphs: what the new model setup does better than the one the project started with.

Old: the published specification as the repository ported it (CO2 and precipitation deviation, constant chance of a loss,
one loss spread, a count times a loss for the yearly total). New: wettest 5 days, cyclone share and rain, river flow, a
year effect for recording, a skewed size model, a modelled chance of a loss (``experiments/fiscal``, candidate i).
"30 Nov" is the model of that date: the new covariates with the old loss size.

Reads earlier result files and ``graph_data.py``'s output; writes ``results/2026-12-02-model-comparison/graphs/*.png``.
Usage: ``pixi run python experiments/comparison/graphs.py``
"""

import textwrap

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")

import matplotlib.pyplot as plt

R = Path("results")
OUT = R / "2026-12-02-model-comparison"
GRAPHS = OUT / "graphs"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
NEW, OLD, MID = "#2a78d6", "#eb6834", "#9a9893"
SOURCE = "Source: experiments/comparison, saved fits and result files of 2026-11-24 to 2026-12-02."
DEFLATOR = 100.0 / 73.6208  # US prices 2015 -> 2025 (EM-DAT CPI column)


def style(axis, grid: str = "y") -> None:
    axis.set_facecolor(SURFACE)
    axis.tick_params(colors=MUTED, length=0, labelsize=8)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    if grid:
        axis.grid(axis=grid, color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)


def finish(figure, path: Path, title: str, subtitle: str, top: float) -> None:
    """Title and subtitle at the top-left, wrapped to the figure's width; ``top`` is where the plots may start."""
    width = int(figure.get_figwidth() * 11)
    lines = textwrap.wrap(title, int(width * 0.74))  # bold type is wider
    figure.text(0.01, 0.985, "\n".join(lines), ha="left", va="top", color=INK, fontsize=12, fontweight="bold")
    sub = "\n".join(textwrap.wrap(subtitle, int(width * 1.18)))
    figure.text(
        0.01,
        0.985 - 0.05 * len(lines) * 8 / figure.get_figheight(),
        sub,
        color=MUTED,
        fontsize=8.5,
        ha="left",
        va="top",
    )
    figure.text(0.01, 0.008, SOURCE, color=MUTED, fontsize=6.5)
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def fmt(value: float) -> str:
    return f"{value:,.0f}"


def score_gains() -> None:
    loo = pl.read_csv(R / "2026-11-30-main-spec" / "loo.csv")
    held = pl.read_csv(OUT / "score_gains.csv").row(0, named=True)
    chance = pl.read_csv(R / "2026-11-30-unpriced-damage" / "comparisons.csv")
    size = pl.read_csv(R / "2026-11-30-large-losses" / "comparisons.csv")

    def pick(table, text):
        row = table.filter(pl.col("test").str.contains(text, literal=True)).row(0, named=True)
        return row["elpd_difference"], row["dse"]

    counts = loo.filter(pl.col("model") == "main", pl.col("against") == "published").row(0, named=True)
    panels = [
        (
            "Disaster counts",
            "new covariates and a year effect vs the published list",
            [
                ("all rows (leave-one-out)", counts["elpd_difference"], counts["dse"]),
                ("held out: 2011-23 from 1990-2010", held["gain"], held["se_countries"]),
            ],
        ),
        (
            "Whether a loss is priced",
            "modelled chance vs one constant chance",
            [
                ("all rows (leave-one-out)", *pick(chance, "LOO priced yes/no: b minus a")),
                ("held out: 2011-23 from 1990-2010", *pick(chance, "2011-2023 priced yes/no: b minus a")),
            ],
        ),
        (
            "Size of a loss",
            "skewed, size-dependent spread vs one spread",
            [
                (
                    "all priced losses (leave-one-out)",
                    *pick(size, "LOO, all priced rows: skewed_by_size minus one_spread"),
                ),
                (
                    "held out: 2011-23 from 1990-2010",
                    *pick(size, "held-out priced sizes 2011-2023: skewed_by_size minus one_spread"),
                ),
            ],
        ),
    ]
    figure, axes = plt.subplots(3, 1, figsize=(8.4, 6.8), dpi=160, facecolor=SURFACE)
    for axis, (title, sub, bars) in zip(axes, panels, strict=True):
        style(axis, "x")
        for k, (label, value, se) in enumerate(bars):
            y = 1 - k
            axis.barh(y, value, height=0.5, color=NEW, edgecolor=SURFACE, linewidth=2)
            axis.plot([value - 2 * se, value + 2 * se], [y, y], color=INK, linewidth=1.2)
            axis.text(
                -0.01, y, label, transform=axis.get_yaxis_transform(), ha="right", va="center", color=MUTED, fontsize=8
            )
            axis.text(value + 2 * se, y, f"  +{fmt(value)}", va="center", color=INK, fontsize=8.5, fontweight="bold")
        axis.axvline(0, color=INK, linewidth=0.8)
        axis.set_yticks([])
        axis.set_xlim(0, max(v + 2 * s for _, v, s in bars) * 1.2)
        axis.set_title(f"{title}: {sub}", loc="left", color=INK, fontsize=8.5, pad=3)
    axes[-1].set_xlabel(
        "gain in log predictive score over the old model (higher is better)",
        color=MUTED,
        fontsize=8,
    )
    figure.tight_layout(rect=(0.22, 0.03, 0.97, 0.84))
    finish(
        figure,
        GRAPHS / "01_predictive_gains.png",
        "The new model predicts better on every part, including years it never saw",
        "Whiskers show 2 standard errors; every gain is larger. Old = the published setup; for loss sizes, the 30 November one-spread model.",
        0.84,
    )


def placebo() -> None:
    ident = pl.read_csv(R / "2026-11-21-identification" / "fits.csv")
    slopes = pl.read_csv(R / "2026-11-30-main-spec" / "slopes.csv")
    old_hydro = ident.filter(pl.col("test") == "test1_time_driver", pl.col("model") == "1a_co2").row(0, named=True)
    old_placebo = ident.filter(pl.col("model") == "2a_geophysical_alone").row(0, named=True)
    names = {
        "rx5day_popmean": "wettest 5 days",
        "tc_share_34kt": "cyclone share",
        "tc_rain_log": "rain along storm tracks",
        "q_annual_max_popmean": "largest river flow",
    }
    rows = [
        (
            "CO2 (old model)",
            (old_hydro["coef_mean"], old_hydro["coef_hdi89_lb"], old_hydro["coef_hdi89_ub"]),
            (old_placebo["coef_mean"], old_placebo["coef_hdi89_lb"], old_placebo["coef_hdi89_ub"]),
            OLD,
        )
    ]
    for term, label in names.items():
        h = slopes.filter(pl.col("model") == "main", pl.col("term") == term).row(0, named=True)
        p = slopes.filter(pl.col("model") == "placebo_main", pl.col("term") == term).row(0, named=True)
        rows.append((f"{label} (new model)", (h["mean"], h["lb"], h["ub"]), (p["mean"], p["lb"], p["ub"]), NEW))
    figure, axis = plt.subplots(figsize=(8.4, 5.2), dpi=160, facecolor=SURFACE)
    style(axis, "x")
    for k, (label, hydro, fake, colour) in enumerate(rows):
        y = len(rows) - 1 - k
        for offset, (mean, low, high), filled in ((0.16, hydro, True), (-0.16, fake, False)):
            axis.plot([low, high], [y + offset] * 2, color=colour, linewidth=2)
            face = colour if filled else SURFACE
            axis.plot(mean, y + offset, "o", markersize=7, color=colour, markerfacecolor=face, markeredgewidth=1.6)
        axis.text(
            -0.01, y, label, transform=axis.get_yaxis_transform(), ha="right", va="center", color=INK, fontsize=8.5
        )
    axis.axvline(0, color=INK, linewidth=0.8)
    axis.set_yticks([])
    axis.set_xlabel("effect per standard deviation on the count of events (89% interval)", color=MUTED, fontsize=8)
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            color=MUTED,
            linestyle="none",
            markersize=7,
            label="real climate disasters (floods, storms)",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            color=MUTED,
            markerfacecolor=SURFACE,
            linestyle="none",
            markersize=7,
            markeredgewidth=1.6,
            label="placebo: earthquakes and volcanoes, which climate cannot cause",
        ),
    ]
    axis.legend(
        handles=handles, frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(-0.3, 1.0), labelcolor=INK
    )
    figure.tight_layout(rect=(0.22, 0.03, 0.97, 0.76))
    finish(
        figure,
        GRAPHS / "02_placebo_test.png",
        "The old CO2 term also 'explains' earthquakes; the new climate measures do not",
        "A real climate effect should show on floods and storms and not on events with no climate pathway.",
        0.76,
    )


def totals() -> None:
    old = pl.read_csv(OUT / "old_totals.csv")
    big = pl.read_csv(R / "2026-11-30-large-losses" / "totals.csv")
    o_all = old.filter(pl.col("period") == "1981-2023").row(0, named=True)

    def pick(model, sample):
        return big.filter(pl.col("model") == model, pl.col("sample") == sample).row(0, named=True)

    b_all, n_all = pick("one_spread", "all years"), pick("skewed_by_size", "all years")
    b_held, n_held = pick("one_spread", "2011-2023 from 1990-2010"), pick("skewed_by_size", "2011-2023 from 1990-2010")
    middle = "30 Nov: new covariates,\noriginal loss model"
    panels = [
        (
            "All years, 1981-2023",
            float(b_all["recorded_busd"]),
            [
                ("old: published setup", o_all["simulated_median"], o_all["lb"], o_all["ub"], OLD),
                (middle, b_all["simulated_busd_median"], b_all["simulated_lb"], b_all["simulated_ub"], MID),
                (
                    "new: skewed loss model",
                    n_all["simulated_busd_median"],
                    n_all["simulated_lb"],
                    n_all["simulated_ub"],
                    NEW,
                ),
            ],
        ),
        (
            "Held out: 2011-23 predicted from 1990-2010",
            float(b_held["recorded_busd"]),
            [
                (middle, b_held["simulated_busd_median"], b_held["simulated_lb"], b_held["simulated_ub"], MID),
                (
                    "new: skewed loss model",
                    n_held["simulated_busd_median"],
                    n_held["simulated_lb"],
                    n_held["simulated_ub"],
                    NEW,
                ),
            ],
        ),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=160, facecolor=SURFACE)
    for axis, (title, recorded, bars) in zip(axes, panels, strict=True):
        style(axis, "x")
        axis.set_xscale("log")
        for k, (label, mid, low, high, colour) in enumerate(bars):
            y = len(bars) - 1 - k
            axis.plot([low, high], [y, y], color=colour, linewidth=5, solid_capstyle="round")
            axis.plot(mid, y, "o", color=SURFACE, markersize=6, markeredgecolor=colour, markeredgewidth=2)
            axis.text(high * 1.08, y, f"{fmt(low)} to {fmt(high)}", va="center", color=INK, fontsize=8)
            axis.text(
                -0.02, y, label, transform=axis.get_yaxis_transform(), ha="right", va="center", color=INK, fontsize=8
            )
        axis.axvline(recorded, color=INK, linewidth=1.4, linestyle=(0, (4, 3)))
        axis.text(
            recorded * 1.05,
            len(bars) - 0.3,
            f"recorded {fmt(recorded)}",
            ha="left",
            color=INK,
            fontsize=8,
            fontweight="bold",
        )
        axis.set_yticks([])
        axis.set_ylim(-0.6, len(bars) - 0.1)
        axis.set_xlim(left=min(b[2] for b in bars) * 0.6, right=max(b[3] for b in bars) * 5)
        axis.set_title(title, loc="left", color=INK, fontsize=9, pad=4)
        axis.set_xlabel("total loss, billion US$: simulated 89% range, dot = median", color=MUTED, fontsize=8)
    figure.tight_layout(rect=(0.0, 0.03, 1, 0.8))
    finish(
        figure,
        GRAPHS / "03_total_losses.png",
        "The old setup simulated about six times the recorded loss; the new one brackets it",
        "All countries added up, billion US$ (2025 prices). Old median 26,900 (range 9,100 to 118,000) against 4,455 recorded; new median 4,570 (3,660 to 5,890). The old setup was not refitted on 1990-2010.",
        0.8,
    )


def calibration() -> None:
    new = pl.read_csv(R / "2026-11-30-large-losses" / "calibration.csv")
    old = pl.read_csv(OUT / "old_calibration.csv")
    figure, axis = plt.subplots(figsize=(7, 5), dpi=160, facecolor=SURFACE)
    style(axis, "y")

    def pick(model):
        mine = new.filter(pl.col("model") == model)
        return mine["point"].to_numpy(), mine["share_below"].to_numpy()

    series = [
        ("old: published setup", old["point"].to_numpy(), old["share_below"].to_numpy(), OLD),
        ("30 Nov: original loss model", *pick("one_spread"), MID),
        ("new: skewed loss model", *pick("skewed_by_size"), NEW),
    ]
    for label, x, y, colour in series:
        axis.plot(x * 100, (y - x) * 100, "-o", color=colour, linewidth=2, markersize=5, label=label)
    axis.axhline(0, color=INK, linewidth=0.8)
    axis.set_xlabel("predicted point of the loss-size distribution (%)", color=MUTED, fontsize=8)
    axis.set_ylabel("recorded losses below it, minus expected (percentage points)", color=MUTED, fontsize=8)
    axis.set_xticks([10, 25, 50, 75, 90, 95, 99])
    axis.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    figure.tight_layout(rect=(0, 0.03, 1, 0.8))
    finish(
        figure,
        GRAPHS / "04_loss_size_calibration.png",
        "Loss sizes: the new model's predicted ranges fit the record more closely",
        "Share of 1,667 recorded priced losses falling below each predicted point, minus the share expected; closer to zero is better. The gain is real but modest.",
        0.8,
    )


def levels() -> None:
    table = pl.read_csv(OUT / "levels.csv")
    order = ["IND", "sea", "NPL", "MAR", "CRI", "LAO", "BFA", "ZMB"]
    names = {
        "IND": "India",
        "sea": "Southeast Asia",
        "NPL": "Nepal",
        "MAR": "Morocco",
        "CRI": "Costa Rica",
        "LAO": "Laos",
        "BFA": "Burkina Faso",
        "ZMB": "Zambia",
    }
    figure, axis = plt.subplots(figsize=(9, 5.4), dpi=160, facecolor=SURFACE)
    style(axis, "x")
    axis.set_xscale("log")
    for k, area in enumerate(order):
        row = table.filter(pl.col("area") == area).row(0, named=True)
        y = len(order) - 1 - k
        for offset, prefix, colour in ((0.17, "old", OLD), (-0.17, "new", NEW)):
            axis.plot(
                [row[f"{prefix}_lb"], row[f"{prefix}_ub"]], [y + offset] * 2, color=colour, linewidth=2, alpha=0.55
            )
            axis.plot(row[f"{prefix}_median"], y + offset, "o", color=colour, markersize=7)
        if row["recorded_musd_per_year"] > 0:
            axis.plot(
                row["recorded_musd_per_year"],
                y,
                "D",
                color=INK,
                markersize=7,
                markerfacecolor=SURFACE,
                markeredgewidth=1.6,
            )
        else:
            axis.text(1.2, y, "recorded: 0", va="center", ha="left", color=INK, fontsize=8)
        axis.text(
            -0.01, y, names[area], transform=axis.get_yaxis_transform(), ha="right", va="center", color=INK, fontsize=9
        )
    axis.set_yticks([])
    axis.set_xlim(1, 2e5)
    axis.set_xlabel(
        "expected yearly priced loss 2014-23, million US$ (2025 prices); lines are 89% ranges", color=MUTED, fontsize=8
    )
    handles = [
        plt.Line2D(
            [],
            [],
            marker="D",
            color=INK,
            markerfacecolor=SURFACE,
            linestyle="none",
            markersize=7,
            markeredgewidth=1.6,
            label="recorded (EM-DAT, priced)",
        ),
        plt.Line2D([], [], marker="o", color=OLD, linestyle="none", markersize=7, label="old model"),
        plt.Line2D([], [], marker="o", color=NEW, linestyle="none", markersize=7, label="new model"),
    ]
    axis.legend(handles=handles, frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    figure.tight_layout(rect=(0.13, 0.03, 0.98, 0.79))
    finish(
        figure,
        GRAPHS / "05_levels_vs_record.png",
        "Today's dollar levels: the old model ran 1.4 to 12 times the record; the new one is nearer, but not everywhere",
        "Expected yearly loss against the 2014-23 record. New model: India and Morocco about equal to the record, Southeast Asia 1.8 times, Laos 2.7, Burkina Faso 4.5, Costa Rica 4.6, Nepal 0.6.",
        0.79,
    )


def future(title: str) -> None:
    new = pl.read_csv(OUT / "new_curves.csv")
    figure, axes = plt.subplots(2, 3, figsize=(11.5, 7), dpi=160, facecolor=SURFACE)
    names = {"LAO": "Laos", "IND": "India", "MAR": "Morocco"}
    periods = [10, 50, 100, 200]
    for column, area in enumerate(["LAO", "IND", "MAR"]):
        old = pl.read_csv(OUT / f"old_curves_{area}.csv")
        first = old.filter(pl.col("year") == 2050, pl.col("quantity") == "once_in_10").row(0, named=True)
        old_gdp = first["population_millions"] * 1e6 * first["gdp_per_capita"] * DEFLATOR
        new_gdp = float(new.filter(pl.col("area") == area, pl.col("case") == "SSP2 2050")["gdp_usd2025"][0])
        for row_index, (kind, label) in enumerate(
            (("usd", "billion US$ (2025 prices), log scale"), ("pct", "% of that year's GDP, log scale"))
        ):
            axis = axes[row_index, column]
            style(axis, "y")
            axis.set_yscale("log")
            axis.set_xscale("log")
            for model, colour, case in (("old", OLD, 2050), ("new", NEW, "SSP2 2050")):
                if model == "old":
                    mine, gdp = old.filter(pl.col("year") == case), old_gdp
                else:
                    mine, gdp = new.filter(pl.col("area") == area, pl.col("case") == case), new_gdp
                mine = mine.filter(pl.col("quantity").is_in([f"once_in_{p}" for p in periods]))
                mine = mine.with_columns(period=pl.col("quantity").str.strip_prefix("once_in_").cast(int)).sort(
                    "period"
                )
                scale = 1e9 if kind == "usd" else gdp / 100.0
                x = mine["period"].to_numpy()
                mid, low, high = (mine[c].to_numpy() / scale for c in ("median_usd2025", "lb_usd2025", "ub_usd2025"))
                ok = mid > 0
                axis.fill_between(
                    x[ok], np.where(low[ok] > 0, low[ok], np.nan), high[ok], color=colour, alpha=0.15, linewidth=0
                )
                axis.plot(
                    x[ok],
                    mid[ok],
                    "-o",
                    color=colour,
                    linewidth=2,
                    markersize=5,
                    label=f"{model} model: median and 89% band",
                )
                if (~ok).any():
                    axis.text(
                        0.03,
                        0.05 + 0.08 * (model == "old"),
                        f"{model} model: zero loss at {', '.join(str(p) for p in x[~ok])}-year",
                        transform=axis.transAxes,
                        color=colour,
                        fontsize=7,
                    )
            axis.set_xticks(periods, [str(p) for p in periods])
            axis.minorticks_off()
            if row_index == 0:
                axis.set_title(names[area], loc="left", color=INK, fontsize=10, fontweight="bold")
            axis.set_xlabel("loss exceeded once in N years", color=MUTED, fontsize=8)
            axis.set_ylabel(label, color=MUTED, fontsize=7.5)
            if column == 0 and row_index == 0:
                axis.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK)
    figure.tight_layout(rect=(0, 0.03, 1, 0.8))
    finish(
        figure,
        GRAPHS / "06_future_curves_2050.png",
        title,
        "Old = the old model with its own trend forecast of population, income and CO2; new = SSP2-4.5 paths. Same return periods and price base (2025 US$). Medians with 89% bands.",
        0.8,
    )


if __name__ == "__main__":
    GRAPHS.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    for step in (score_gains, placebo, totals, calibration, levels):
        step()
        print("done", step.__name__, flush=True)
    if all((OUT / f"old_curves_{a}.csv").exists() for a in ("LAO", "IND", "MAR")):
        future(
            "A 2050 yearly loss curve: the two models roughly agree for Laos at 100 years; the old one is 14 times higher for India and 2.7 times for Morocco"
        )
        print("done future", flush=True)
