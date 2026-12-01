"""
What the chosen loss-size model (see ``size_tail.py``) changes: totals by chance version and by period, case-country
expected losses beside the recorded ones, and two checks needed before using it for scenarios (a larger predicted location must give a
larger mean loss; how far any mean loss exceeds GDP in the case countries and Southeast Asia).

Usage: ``pixi run python experiments/main_spec/tail_effects.py`` (after ``size_tail.py``)
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from spec import IDATA, build_panel, load_experiment

from climate_risk.models.damage import TARGET

tail = load_experiment("main_spec", "size_tail", "size_tail")
unpriced = tail.unpriced
CHOSEN = "skewed_by_size"
SEA = ["MMR", "THA", "LAO", "KHM", "VNM", "IDN", "MYS", "PHL", "TLS"]
PERIODS = ((1981, 1990), (1991, 2000), (2001, 2010), (2011, 2023), (2014, 2023))


def main() -> None:
    panel = unpriced.flags(build_panel())
    observed = panel[TARGET].fill_null(0).to_numpy()
    priced = panel["priced"].to_numpy()
    gdp = np.exp(panel["ln_gdp_pc"].to_numpy()) * panel["population"].to_numpy() * 1e3  # thousand US$
    with xr.open_datatree(IDATA / f"size_{CHOSEN}_all.nc") as idata:
        p = tail.parts(idata, panel, panel, tail.THIN)
    size = tail.expected_size(p)
    draws = len(size)

    chance = {
        "a": np.repeat(unpriced.constant_chance(int(priced.sum()), panel.height, draws)[:, None], panel.height, 1)
    }
    for version in unpriced.VERSIONS:
        with xr.open_datatree(IDATA / f"all_occurrence_{version}.nc") as occurrence:
            chance[version] = expit(unpriced.linear(occurrence, panel, panel))[:: tail.THIN]

    totals = [tail.total_row(f"chance {v}", "all years", p, chance[v], float(observed.sum()) / 1e6) for v in ("a", "b")]
    pl.DataFrame(totals).write_csv(tail.RESULTS / "chosen_totals.csv")

    recent = panel["year"].is_between(*unpriced.RECENT).to_numpy()
    iso = panel["ISO"].to_numpy()

    # Simulated totals (chance version b) against the record, by period: all countries and Southeast Asia.
    periods = []
    for first, last in PERIODS:
        during = panel["year"].is_between(first, last).to_numpy()
        for name, mine in (("all", during), ("sea", during & np.isin(iso, SEA))):
            subset = {k: (v[:, mine] if v.shape[1] > 1 else v) for k, v in p.items()}
            recorded = float(observed[mine].sum()) / 1e6
            row = tail.total_row("chance b", f"{first}-{last}", subset, chance["b"][:, mine], recorded)
            periods.append({"countries": name, **row})
    pl.DataFrame(periods).write_csv(tail.RESULTS / "recent_totals.csv")
    losses = []
    for version, probability in chance.items():
        loss = probability * size / 1000  # million US$
        for name, members in [*((c, [c]) for c in unpriced.CASES), ("sea", SEA)]:
            mine = recent & np.isin(iso, members)
            years = unpriced.RECENT[1] - unpriced.RECENT[0] + 1
            values = loss[:, mine].sum(axis=1) / years
            low, high = unpriced.interval(values)
            losses.append(
                {
                    "version": version,
                    "ISO": name,
                    "expected_musd_median": float(np.median(values)),
                    "lb": low,
                    "ub": high,
                    "recorded_musd": float(observed[mine].sum()) / 1000 / years,
                }
            )
    pl.DataFrame(losses).write_csv(tail.RESULTS / "chosen_expected_loss.csv")

    # Mean loss against the location, per draw, over the locations the data span.
    grid = np.linspace(p["mu"].min(), p["mu"].max(), 200)
    with xr.open_datatree(IDATA / f"size_{CHOSEN}_all.nc") as idata:
        sigma, slope, alpha = (
            unpriced.draws_of(idata, name)[:: tail.THIN][:, None] for name in ("sigma", "spread_slope", "skew")
        )
    spread = sigma * np.exp(slope * (np.clip(grid, *tail.SPAN) - tail.CENTRE))
    curve = tail.expected_size({"mu": np.broadcast_to(grid, spread.shape), "spread": spread, "alpha": alpha})
    rising = np.diff(curve, axis=1) > 0
    ratio = size.mean(axis=0) / gdp
    shown = np.isin(iso, [*unpriced.CASES, *SEA])
    checks = {
        "location_lowest": float(grid[0]),
        "location_highest": float(grid[-1]),
        "share_of_draws_where_mean_rises_throughout": float(rising.all(axis=1).mean()),
        "share_of_steps_rising": float(rising.mean()),
        "largest_mean_loss_over_gdp_case_and_sea": float(ratio[shown].max()),
        "largest_mean_loss_over_gdp_all": float(ratio.max()),
        "countries_with_mean_loss_above_gdp": len(set(iso[ratio > 1])),
        "largest_recorded_loss_over_gdp": float((observed / gdp).max()),
    }
    pl.DataFrame([checks]).write_csv(tail.RESULTS / "chosen_checks.csv")
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(14)
    print(pl.DataFrame(totals), pl.DataFrame(losses), checks, sep="\n")


if __name__ == "__main__":
    main()
