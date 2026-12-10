"""Task 7 Dec b: two graphs of the model's damage against EM-DAT's recorded loss, Viet Nam, past years."""

import importlib.util
import sys

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vnm_run as r

from vnm_run import ISO, levels, run_level

HERE = Path(__file__).resolve().parent
OUT = r.OUT
spec = importlib.util.spec_from_file_location("record_run", HERE.parent / "record_check" / "run.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
MARK = (2000, 2010, 2018)
BLUE, ORANGE, INK, GREY = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8985"


def yearly() -> None:
    design, recorded, _ = levels.d.damage_design()
    size = levels.draws_from(run_level.posterior_of(rc.SIZE), design, levels.SIZE_SCALARS, rc.HISTORIES)
    chance = levels.draws_from(run_level.posterior_of(rc.CHANCE), design, (), rc.HISTORIES)
    year, iso = design.rows["year"].to_numpy(), design.rows["ISO"].to_numpy()
    rows = np.flatnonzero(iso == ISO)
    parts = levels.damage_parts(size, chance, design, rows, held=False)
    rng = np.random.default_rng(7)
    sims = (
        np.stack(
            [
                rc.simulate_totals({k: (v[:, [i]] if v.shape[1] > 1 else v) for k, v in parts.items()}, rng)
                for i in range(len(rows))
            ],
            1,
        )
        / 1000
    )
    q = np.quantile(sims, [0.05, 0.125, 0.25, 0.5, 0.75, 0.875, 0.95], axis=0)
    mean = sims.mean(axis=0)
    obs = recorded[rows] / 1000
    yrs = year[rows]
    pl.DataFrame(
        {
            "year": yrs,
            "recorded_musd": obs,
            "sim_p05": q[0],
            "sim_p125": q[1],
            "sim_p25": q[2],
            "sim_median": q[3],
            "sim_p75": q[4],
            "sim_p875": q[5],
            "sim_p95": q[6],
            "sim_mean": mean,
        }
    ).write_csv(OUT / "yearly-record-vs-model.csv", float_precision=2)
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=150)
    ax.fill_between(yrs, q[0], q[6], color=BLUE, alpha=0.12, lw=0, label="model, 90% range of a year's loss")
    ax.fill_between(yrs, q[1], q[5], color=BLUE, alpha=0.2, lw=0, label="model, 75% range")
    ax.fill_between(yrs, q[2], q[4], color=BLUE, alpha=0.3, lw=0, label="model, 50% range")
    ax.plot(yrs, q[3], color=BLUE, lw=1.5, label="model median")
    ax.plot(yrs, mean, color=BLUE, lw=1, ls="--", label="model mean")
    ax.plot(yrs, obs, "o", color=ORANGE, ms=4, label="EM-DAT recorded (priced losses)")
    for y in MARK:
        ax.axvline(y, color=GREY, lw=0.6, ls=":")
    f = pl.read_csv(OUT / "yearly-future.csv")
    today = f.filter(pl.col("ssp") == 0)
    two = pl.concat([today, f.filter(pl.col("ssp") == 2)]).sort("year")
    fy = two["year"].to_numpy()
    ax.fill_between(fy, two["p05"], two["p95"], color=BLUE, alpha=0.12, lw=0)
    ax.fill_between(fy, two["p125"], two["p875"], color=BLUE, alpha=0.2, lw=0)
    ax.fill_between(fy, two["p25"], two["p75"], color=BLUE, alpha=0.3, lw=0)
    ax.plot(fy, two["median"], color=BLUE, lw=1.5)
    ax.plot(fy, two["mean"], color=BLUE, lw=1, ls="--")
    for ssp, colour in ((1, "#1b9e77"), (3, "#7570b3"), (5, "#d95f02")):
        t = pl.concat([today, f.filter(pl.col("ssp") == ssp)]).sort("year")
        ax.plot(t["year"], t["median"], color=colour, lw=1.2, label=f"SSP{ssp} median (solid), mean (dashed)")
        ax.plot(t["year"], t["mean"], color=colour, lw=1, ls="--")
    ax.axvline(2023.5, color=GREY, lw=0.8)
    ax.text(
        2024, 2e4, "projection (SSP2 band;\nthin lines: median and mean, other SSPs)", fontsize=7, color=GREY, va="top"
    )
    ax.set_xlim(1982, 2051)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(0, 3e4)
    ax.set_ylabel("million 2025 US$ per year (symlog)")
    ax.set_title(
        "Viet Nam: model loss each year (that year's weather, population, income) vs EM-DAT", loc="left", fontsize=11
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
    fig.savefig(OUT / "graph1-yearly-vnm.png")
    plt.close(fig)
    return dict(zip(yrs.tolist(), obs.tolist(), strict=True))


def curves_vs_record(recorded: dict) -> None:
    c = pl.read_csv(OUT / "vietnam-curves.csv").filter(
        pl.col("quantity").str.starts_with("once_in"), pl.col("year").is_in(MARK)
    )
    c = c.with_columns(period=pl.col("quantity").str.strip_prefix("once_in_").cast(int))
    old = {100: [6744, 9229, 9076], 50: [3854, 4439, 4861], 10: [517, 523, 673], 4: [77, 72, 100]}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), dpi=150, sharey=True)
    for ax, (k, y) in zip(axes[:3], enumerate(MARK), strict=True):
        t = c.filter(pl.col("year") == y).sort("period")
        x = t["period"].to_numpy()
        ax.fill_between(x, t["perdraw_lb_usd2025"] / 1e6, t["perdraw_ub_usd2025"] / 1e6, color=BLUE, alpha=0.18, lw=0)
        ax.plot(
            x, t["headline_usd2025"] / 1e6, "-o", color=BLUE, ms=3, label="new model, curve of that year (89% band)"
        )
        ax.plot(list(old), [v[k] for v in old.values()], "s", color=INK, mfc="none", label="chapter Table 1.3")
        ax.axhline(recorded[y], color=ORANGE, lw=1.5, label=f"EM-DAT recorded {y}: {recorded[y]:,.0f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([2, 4, 10, 50, 100, 200], ["2", "4", "10", "50", "100", "200"])
        ax.minorticks_off()
        ax.set_title(str(y), loc="left")
        ax.set_xlabel("loss exceeded once in N years")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ax = axes[3]
    f = pl.read_csv(OUT / "vietnam-curves.csv").filter(
        pl.col("quantity").str.starts_with("once_in"), pl.col("year") == 2055
    )
    f = f.with_columns(period=pl.col("quantity").str.strip_prefix("once_in_").cast(int)).sort("period")
    wide = f.pivot(on="ssp", index="period", values="headline_usd2025").sort("period")
    x = wide["period"].to_numpy()
    cols = {s: wide[str(s)].to_numpy() / 1e6 for s in (1, 2, 3, 5)}
    ax.fill_between(
        x,
        np.min(list(cols.values()), axis=0),
        np.max(list(cols.values()), axis=0),
        color=BLUE,
        alpha=0.18,
        lw=0,
        label="SSP range (headlines)",
    )
    for s, colour in ((1, "#1b9e77"), (2, BLUE), (3, "#7570b3"), (5, "#d95f02")):
        ax.plot(x, cols[s], "-o", ms=3, lw=1.6 if s == 2 else 1, color=colour, label=f"SSP{s}")
    ax.plot([100, 50, 10, 4], [17974, 9212, 1108, 160], "s", color=INK, mfc="none", label="chapter Table 1.3")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2, 4, 10, 50, 100, 200], ["2", "4", "10", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_title("2055 (future: no record)", loc="left")
    ax.set_xlabel("loss exceeded once in N years")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("million 2025 US$ per year (log)")
    fig.suptitle(
        "Viet Nam: loss curve of each past year against that year's recorded loss, and the 2055 SSP range",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT / "graph2-curves-vs-record.png")
    plt.close(fig)


if __name__ == "__main__":
    rec = yearly()
    print({y: round(rec[y], 1) for y in MARK})
    curves_vs_record(rec)
