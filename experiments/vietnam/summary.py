"""Task 7 Dec b: tables of the Viet Nam summary from the saved results (prints markdown; copies the curves CSV)."""

from pathlib import Path

import polars as pl

R = Path("results/2026-12-07-vietnam")
c = pl.read_csv(R / "vietnam-curves.csv")
old = {
    "once_in_100": [6744, 9229, 9076, 9924, 12777, 17974],
    "once_in_50": [3854, 4439, 4861, 5549, 6394, 9212],
    "once_in_10": [517, 523, 673, 670, 877, 1108],
    "once_in_4": [77, 72, 100, 96, 142, 160],
}
years = [2000, 2010, 2018, 2030, 2045, 2055]
names = {"once_in_100": "100-year", "once_in_50": "50-year", "once_in_10": "10-year", "once_in_4": "4-year"}


def get(q, y, s=2, col="headline_usd2025"):
    t = c.filter(pl.col("quantity") == q, pl.col("year") == y)
    if y >= 2024:
        t = t.filter(pl.col("ssp") == s)
    return t[col][0] / (1e6 if not q.startswith("count") else 1)


L = [
    "## Table 1. Old (chapter Table 1.3) vs new, million 2025 US$, SSP2 (new: pooled headline; 89% band of per-draw curves)",
    "| Return | | " + " | ".join(map(str, years)) + " |",
    "|---|---|" + "---|" * 6,
]
for q in names:
    L.append(f"| {names[q]} | old | " + " | ".join(f"{v:,}" for v in old[q]) + " |")
    L.append("| | new | " + " | ".join(f"{get(q, y):,.0f}" for y in years) + " |")
    L.append(
        "| | band | "
        + " | ".join(
            f"{get(q, y, 2, 'perdraw_lb_usd2025'):,.0f}-{get(q, y, 2, 'perdraw_ub_usd2025'):,.0f}" for y in years
        )
        + " |"
    )
    L.append("| | new/old | " + " | ".join(f"{get(q, y) / o:.1f}" for y, o in zip(years, old[q], strict=True)) + " |")
L.append("| EAL | new | " + " | ".join(f"{get('expected', y):,.0f}" for y in years) + " |")
L.append(
    "| EAL | band | "
    + " | ".join(
        f"{get('expected', y, 2, 'perdraw_lb_usd2025'):,.0f}-{get('expected', y, 2, 'perdraw_ub_usd2025'):,.0f}"
        for y in years
    )
    + " |"
)
L += [
    "",
    "## Table 2. SSP range of the new curves, million 2025 US$ (SSP1 / SSP2 / SSP3 / SSP5; past years have one path)",
    "| Return | 2030 | 2045 | 2055 |",
    "|---|---|---|---|",
]
for q in [*names, "expected"]:
    L.append(
        f"| {names.get(q, 'EAL')} | "
        + " | ".join(" / ".join(f"{get(q, y, s):,.0f}" for s in (1, 2, 3, 5)) for y in (2030, 2045, 2055))
        + " |"
    )
L += ["", "## Table 3. Growth, SSP2", "| Level | 2055/2000 old | new | 2045/2018 old | new |", "|---|---|---|---|---|"]
for q in names:
    o = old[q]
    L.append(
        f"| {names[q]} | {o[5] / o[0]:.2f} | {get(q, 2055) / get(q, 2000):.2f} | {o[4] / o[2]:.2f} | {get(q, 2045) / get(q, 2018):.2f} |"
    )
L.append(
    f"| EAL | n/a | {get('expected', 2055) / get('expected', 2000):.2f} | n/a | {get('expected', 2045) / get('expected', 2018):.2f} |"
)
L += [
    "",
    "## Table 4. Mean yearly count (95% range of the mean over draws and climate models; predictive 97.5th percentile of a year's count)",
    "| Year | mean | 95% | predictive 97.5th |",
    "|---|---|---|---|",
]
for y in years:
    L.append(
        f"| {y} (recording held at 2023) | {get('count_mean', y):.2f} | {get('count_mean', y, 2, 'perdraw_lb_usd2025'):.1f}-{get('count_mean', y, 2, 'perdraw_ub_usd2025'):.1f} | {get('count_predictive_p97_5', y):.0f} |"
    )
for r in pl.read_csv(R / "counts-fitted.csv").iter_rows(named=True):
    L.append(
        f"| {r['window']} fitted, own year effect | {r['fitted_mean']:.2f} | {r['lb95']:.1f}-{r['ub95']:.1f} | {r['predictive_p97_5']:.0f} (recorded {r['recorded_mean']:.1f}) |"
    )
rc = pl.read_csv(R / "record-check.csv").filter(pl.col("area") == "VNM").row(0, named=True)
L += [
    "",
    "## Table 5. Record check, Viet Nam (observed covariates; pass = recorded total between 5th and 95th percentile)",
    "| Window | recorded total (M US$) | simulated 5th / median / 95th | percentile | pass | EAL/record | median-10-yr-mean/record |",
    "|---|---|---|---|---|---|---|",
]
for w in ("2014-23", "1981-2023"):
    L.append(
        f"| {w} | {rc[f'recorded_total_{w}']:,.0f} | {rc[f'sim_p05_{w}']:,.0f} / {rc[f'sim_median_{w}']:,.0f} / {rc[f'sim_p95_{w}']:,.0f} | {rc[f'percentile_{w}']:.0f} | {rc[f'pass_{w}']} | {rc[f'eal_over_record_{w}']:.2f} | {rc[f'median_over_record_{w}']:.2f} |"
    )
d = pl.read_csv(R / "drivers.csv")
L += [
    "",
    "## Table 6. Drivers, SSP2, EAL million 2025 US$ (exposure only = population and income moved, weather as observed; climate only = the reverse)",
    "| Year | income x2023 | both | exposure only | climate only |",
    "|---|---|---|---|---|",
]
for y in years:
    t = d.filter(pl.col("year") == y)
    g = lambda n: t.filter(pl.col("run") == n)["eal"][0]
    L.append(
        f"| {y} | {t['income_growth'][0]:.2f} | {g('both'):,.0f} | {g('exposure_only'):,.0f} | {g('climate_only'):,.0f} |"
    )
print("\n".join(L))
