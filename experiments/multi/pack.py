"""
Standard country pack: one page for a country with damage, deaths and people affected side by side.

Needs ``country_series.py ISO`` (graphs and curves per series) and the driver split (``experiments/drivers/decompose.py ISO [deaths|affected]``);
the pack runs the missing ones. Adds: the headline table, the fit table (percentile of the recorded totals in 2,000 simulated histories,
years outside the 75% range), the driver chart, and plain-words reliability flags. Output: ``results/2026-12-08-multi/<iso>-pack.md`` (+ the driver chart).

Usage: ``pixi run python experiments/multi/pack.py ISO``
"""

import subprocess
import sys

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import country_series as cs
import people_model as m

OUT = cs.OUT
DRIVERS = Path("results/2026-12-07-drivers")
NAMES = ("damage", "deaths", "affected")
TITLE = {"damage": "Damage (billion 2025 US$)", "deaths": "Deaths (persons)", "affected": "People affected (persons)"}
WINDOWS = {"2014-23": (2014, 2023), "1981-2023": (1981, 2023)}
DRIVER_COLOURS = {"population": "#7570b3", "income": "#eb6834", "rain": "#2a78d6", "cyclones": "#1b9e77"}


def ensure(iso: str) -> None:
    if not all((OUT / f"{iso.lower()}-{s}-curves.csv").exists() for s in NAMES):
        subprocess.run(["pixi", "run", "python", str(HERE / "country_series.py"), iso], check=True)
    for s in NAMES:
        f = DRIVERS / (f"{iso.lower()}-drivers.csv" if s == "damage" else f"{iso.lower()}-{s}-drivers.csv")
        if not f.exists():
            subprocess.run(
                [
                    "pixi",
                    "run",
                    "python",
                    str(HERE.parent / "drivers" / "decompose.py"),
                    iso,
                    *([] if s == "damage" else [s]),
                ],
                check=True,
            )


def fit_table(iso: str) -> dict[str, dict]:
    panel = m.load_panel()
    c = cs.curves.Curves([iso], spec="v2")
    out = {}
    for name in NAMES:
        s = cs.Series(name, c, panel)
        parts, rows = s.past_parts(iso)
        pop = rows["population"].to_numpy()
        scale = (1e-6 if name == "damage" else 1.0) * (pop if name == "affected" else 1.0)
        sims = cs.simulate(parts, np.random.default_rng(3)) * scale
        rec = rows[cs.SERIES[name]["record"]].fill_null(0).to_numpy() * (1e-6 if name == "damage" else 1.0)
        year = rows["year"].to_numpy()
        row = {"years_with_record": int((rec > 0).sum()), "largest": float(rec.max())}
        for w, (a, b) in WINDOWS.items():
            sel = (year >= a) & (year <= b)
            tot, r = sims[:, sel].sum(1), rec[sel].sum()
            lo, hi = np.quantile(tot, [0.05, 0.95])
            row[f"pct_{w}"] = 100 * ((tot < r).mean() + 0.5 * (tot == r).mean())
            row[f"pass_{w}"] = bool(lo <= r <= hi)
            row[f"recorded_mean_{w}"] = r / (b - a + 1)
            row[f"model_mean_{w}"] = float(tot.mean() / (b - a + 1))
        y = pl.read_csv(OUT / f"{iso.lower()}-{name}-yearly-record-vs-model.csv").filter(
            pl.col("year").is_between(1990, 2023)
        )
        row["outside75"] = int((y["recorded"] > y["q87"]).sum() + (y["recorded"] < y["q12"]).sum())
        row["population_2023"] = float(pop[-1])
        out[name] = row
    return out


def driver_chart(iso: str) -> dict[str, dict]:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=150)
    res = {}
    for ax, name in zip(axes, NAMES, strict=True):
        f = DRIVERS / (f"{iso.lower()}-drivers.csv" if name == "damage" else f"{iso.lower()}-{name}-drivers.csv")
        d = (
            pl.read_csv(f)
            .filter(pl.col("metric") == "EAL", pl.col("year") == 2055, pl.col("ssp") == 2)
            .row(0, named=True)
        )
        res[name] = d
        keys = ["population", "income", "rain", "cyclones"]
        vals = [d[f"{k}_ratio"] for k in keys]
        ax.bar(keys, np.log(vals), color=[DRIVER_COLOURS[k] for k in keys])
        ax.axhline(np.log(d["total_ratio"]), color="#0b0b0b", lw=1.2, ls="--", label=f"total x{d['total_ratio']:.2f}")
        ax.axhline(0, color="#8a8985", lw=0.8)
        ticks = [0.4, 0.75, 1, 1.5, 2, 3, 4]
        ax.set_ylim(np.log(0.35), np.log(4.5))
        ax.set_yticks(np.log(ticks), [f"x{t}" for t in ticks])
        for i, v in enumerate(vals):
            ax.text(i, np.log(v) + (0.03 if v >= 1 else -0.08), f"x{v:.2f}", ha="center", fontsize=8)
        ax.set_title(TITLE[name], loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    fig.suptitle(
        f"{iso}: change in expected annual figure, 2055 vs 2023 (SSP2), by driver (effects multiply to the total)",
        x=0.01,
        ha="left",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"{iso.lower()}-pack-drivers.png")
    plt.close(fig)
    return res


def flags(iso: str, fit: dict[str, dict]) -> list[str]:
    out = []
    for name, f in fit.items():
        if f["years_with_record"] < 5:
            out.append(
                f"**{TITLE[name]}**: only {f['years_with_record']} years with a record in 43, so the curves rest mostly on the pooled model; bands are wide."
            )
        for w in WINDOWS:
            if not f[f"pass_{w}"]:
                tail = "low" if f[f"pct_{w}"] < 50 else "high"
                out.append(
                    f"**{TITLE[name]}**: the recorded total for {w} is in the {tail} tail of the model (percentile {f[f'pct_{w}']:.0f}); the model gives {'more' if tail == 'low' else 'less'} than recorded."
                )
        r = f["model_mean_2014-23"] / f["recorded_mean_2014-23"] if f["recorded_mean_2014-23"] > 0 else float("inf")
        if r > 3 or r < 1 / 3:
            out.append(
                f"**{TITLE[name]}**: expected annual figure for 2014-23 is {r:.1f}x the recorded mean; use the levels as relative change."
            )
        if f["outside75"] > 12:
            out.append(
                f"**{TITLE[name]}**: {f['outside75']} of 34 years since 1990 fall outside the 75% range (about 8 expected)."
            )
        if name == "affected":
            t = pl.read_csv(OUT / f"{iso.lower()}-affected-curves.csv").filter(
                pl.col("quantity") == "once_in_100", pl.col("year") == 2023
            )
            if float(t["headline"][0]) > f["population_2023"] * 1e6:
                out.append(
                    f"**{TITLE[name]}**: the 100-year level is above the country's population ({f['population_2023']:.0f} million); expected for very small states only."
                )
    return out or ["No reliability flags."]


def main(iso: str) -> None:
    ensure(iso)
    fit = fit_table(iso)
    drivers = driver_chart(iso)
    lo = iso.lower()
    L = [
        f"# {iso}: standard country pack (damage, deaths, people affected)\n",
        "Main spec v2 method; hydrometeorological events (floods, storms, wet mass movement) from EM-DAT. three warming cases (lower, central, higher; population and income on the same middle-of-the-road path in all three); weather by CMIP6 delta method; recording held at 2023; pooled predictive headline, per-draw 89% range. 2023 is the model's today, 2026 the current year.\n",
        "## Reliability flags\n",
        *[f"- {x}" for x in flags(iso, fit)],
        "\n## 1. Headline table (SSP2)\n",
        "| Series | Years with a record (of 43) | Largest recorded year | Expected per year 2023 | 2026 | 2055 | 100-year 2023 | 2055 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in NAMES:
        t = pl.read_csv(OUT / f"{lo}-{name}-curves.csv")
        g = lambda q, y: float(
            t.filter(pl.col("quantity") == q).filter(
                (pl.col("year") == 2023) if y == 2023 else (pl.col("year") == y) & (pl.col("ssp") == 2)
            )["headline"][0]
        )
        f = lambda x: cs.fmt(x, name)  # noqa: E731
        L.append(
            f"| {TITLE[name]} | {fit[name]['years_with_record']} | {f(fit[name]['largest'])} | {f(g('expected', 2023))} | {f(g('expected', 2026))} | {f(g('expected', 2055))} | {f(g('once_in_100', 2023))} | {f(g('once_in_100', 2055))} |"
        )
    L += [
        "\n## 2. Fit against EM-DAT\n",
        "| Series | Recorded mean per year 2014-23 | Model expected per year 2014-23 | Percentile of record 2014-23 | 1981-2023 | Pass (5-95%) | Years outside 75% range 1990-2023 (of 34) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in NAMES:
        x = fit[name]
        f = lambda v: cs.fmt(v, name)  # noqa: E731
        L.append(
            f"| {TITLE[name]} | {f(x['recorded_mean_2014-23'])} | {f(x['model_mean_2014-23'])} | {x['pct_2014-23']:.0f} | {x['pct_1981-2023']:.0f} | {'both' if x['pass_2014-23'] and x['pass_1981-2023'] else 'no'} | {x['outside75']} |"
        )
    L += [
        "\n## 3. What drives the change to 2055 (SSP2, expected annual figure)\n",
        f"![drivers]({lo}-pack-drivers.png)\n",
        "| Series | Total | Population | Income | Rain | Cyclones |",
        "|---|---|---|---|---|---|",
    ]
    for name in NAMES:
        d = drivers[name]
        L.append(
            f"| {TITLE[name]} | x{d['total_ratio']:.2f} | x{d['population_ratio']:.2f} | x{d['income_ratio']:.2f} | x{d['rain_ratio']:.2f} | x{d['cyclones_ratio']:.2f} |"
        )
    L += ["\n## 4. Graphs: record vs model, and projection to 2055\n"] + [
        f"![{n} yearly]({lo}-{n}-graph1-yearly.png)\n" for n in NAMES
    ]
    L += ["## 5. Return-period curves, today and going forward\n"] + [
        f"![{n} curves]({lo}-{n}-graph2-curves.png)\n" for n in NAMES
    ]
    L += [
        "## 6. Return-period tables (10-500 years; 2023, 2026, 2030, 2045, 2055; SSP2 headline with 89% range, lower / higher warming beneath)\n"
    ]
    L += [(OUT / f"{lo}-{n}-table.md").read_text() for n in NAMES]
    (OUT / f"{lo}-pack.md").write_text("\n".join(L))
    print("\n".join(L[:24]))


if __name__ == "__main__":
    main(sys.argv[1])
