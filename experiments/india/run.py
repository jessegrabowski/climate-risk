"""
India (IND): loss curves going forward on the current main spec (v2), table at 10, 50, 100, 250 and 500 years, and the graph.

Today (2023 conditions, observed weather) and 2030, 2045, 2055 under SSP1, 2, 3 and 5 (population and GDP per head along the SSP,
CMIP6 delta method for the weather, recording held at 2023). Million/billion 2025 US$. Same method as Viet Nam (``experiments/vietnam``).

Usage: ``pixi run python experiments/india/run.py``
"""

import sys

from pathlib import Path

import matplotlib
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
for sub in ("fiscal", "scenarios", "main_spec"):
    sys.path.insert(0, str(HERE.parent / sub))

import curves

ISO = "IND"
OUT = Path("results/2026-12-07-india")
YEARS, SSPS = (2030, 2045, 2055), (1, 2, 3, 5)
LEVELS = (10, 50, 100, 250, 500)
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#0b0b0b"
SSP_COLOURS = {1: "#1b9e77", 2: BLUE, 3: "#7570b3", 5: "#d95f02"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c = curves.Curves([ISO], spec="v2")
    rows = []
    for year, ssp in [(None, None)] + [(y, s) for y in YEARS for s in SSPS]:
        result, _ = c.curve(ISO, [ISO], year, ssp)
        rows += result
        print(
            year,
            ssp,
            {
                r["quantity"]: round(r["headline_usd2025"] / 1e9, 1)
                for r in result
                if r["quantity"] in ("once_in_10", "once_in_100", "once_in_500", "expected")
            },
            flush=True,
        )
    table = pl.DataFrame(rows, infer_schema_length=None)
    table.write_csv(OUT / "india-curves.csv", float_precision=4)
    peak = c.panel.filter(pl.col("ISO") == ISO)
    recorded = peak[curves.tail.TARGET].fill_null(0).max() / 1e6  # thousand US$ -> billion US$
    plot(table, float(recorded))
    markdown(table)


def get(table: pl.DataFrame, quantity: str, year: int, ssp: int, column: str = "headline_usd2025") -> float:
    t = table.filter(pl.col("quantity") == quantity)
    t = t.filter(pl.col("year") == 2023) if year == 2023 else t.filter(pl.col("year") == year, pl.col("ssp") == ssp)
    return t[column][0] / 1e9


def markdown(table: pl.DataFrame) -> None:
    lines = ["| Return period | 2023 (today) | 2030 | 2045 | 2055 |", "|---|---|---|---|---|"]
    for n in LEVELS:
        q = f"once_in_{n}"
        cells = [
            f"{get(table, q, 2023, 0):,.1f} ({get(table, q, 2023, 0, 'perdraw_lb_usd2025'):,.1f}-{get(table, q, 2023, 0, 'perdraw_ub_usd2025'):,.1f})"
        ]
        for y in YEARS:
            two = f"{get(table, q, y, 2):,.1f} ({get(table, q, y, 2, 'perdraw_lb_usd2025'):,.1f}-{get(table, q, y, 2, 'perdraw_ub_usd2025'):,.1f})"
            rng = " / ".join(f"{get(table, q, y, s):,.1f}" for s in SSPS)
            cells.append(f"{two}<br>SSP1/2/3/5: {rng}")
        lines.append(f"| {n}-year | " + " | ".join(cells) + " |")
    q = "expected"
    lines.append(
        "| EAL | "
        + " | ".join(
            [f"{get(table, q, 2023, 0):,.1f}"]
            + [
                f"{get(table, q, y, 2):,.1f}<br>SSP1/2/3/5: " + " / ".join(f"{get(table, q, y, s):,.1f}" for s in SSPS)
                for y in YEARS
            ]
        )
        + " |"
    )
    (OUT / "india-table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(table: pl.DataFrame, recorded: float) -> None:
    levels = table.filter(pl.col("quantity").str.starts_with("once_in")).with_columns(
        period=pl.col("quantity").str.strip_prefix("once_in_").cast(int)
    )
    today = levels.filter(pl.col("year") == 2023).sort("period")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150, sharey=True)
    for ax, y in zip(axes, YEARS, strict=True):
        ax.plot(today["period"], today["headline_usd2025"] / 1e9, color=ORANGE, lw=1.5, ls="--", label="today (2023)")
        two = levels.filter(pl.col("year") == y, pl.col("ssp") == 2).sort("period")
        ax.fill_between(
            two["period"],
            two["perdraw_lb_usd2025"] / 1e9,
            two["perdraw_ub_usd2025"] / 1e9,
            color=BLUE,
            alpha=0.15,
            lw=0,
            label="SSP2 89% band",
        )
        for s in SSPS:
            t = levels.filter(pl.col("year") == y, pl.col("ssp") == s).sort("period")
            ax.plot(
                t["period"],
                t["headline_usd2025"] / 1e9,
                "-o",
                ms=3,
                lw=1.8 if s == 2 else 1,
                color=SSP_COLOURS[s],
                label=f"SSP{s}",
            )
        ax.axhline(recorded, color=INK, lw=0.8, ls=":", label=f"largest recorded year (EM-DAT): {recorded:,.1f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([2, 10, 50, 100, 250, 500], ["2", "10", "50", "100", "250", "500"])
        ax.minorticks_off()
        ax.set_title(str(y), loc="left")
        ax.set_xlabel("loss exceeded once in N years")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("billion 2025 US$ per year (log)")
    fig.suptitle(
        "India: yearly priced loss by return period, going forward (current model, spec v2)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT / "india-curves-future.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
