"""
Record check of the people series: simulated totals against recorded EM-DAT totals (hydrometeorological events), observed covariates.
Per series, 2,000 simulated histories (one per posterior draw, chance and size paired by index). Per country and window (2014-23, 1981-2023)
the percentile of the recorded total; pass = 5th to 95th. Also, for IND and VNM, the share of years 1990-2023 outside the 75% interval.
Usage: ``pixi run python experiments/people/record_check.py deaths|affected``
"""

import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import people_model as m
import size_tail as tail

from climate_risk.models.damage import MIN_MU

U = tail.unpriced
OUT = Path("results/2026-12-07-people")
WINDOWS = {"2014-23": (2014, 2023), "1981-2023": (1981, 2023)}
N = 2000


def main(series: str) -> None:
    panel = m.load_panel()
    cfg = m.CONFIG[series]
    size, chance = (az.from_netcdf(m.FITS / f) for f in (f"{series}_size.nc", f"{series}_chance_b.nc"))
    keep = np.linspace(0, 8000 - 1, N).astype(int)
    lin = U.linear(size, panel, panel)[keep]
    p = 1 / (1 + np.exp(-U.linear(chance, panel, panel)[keep]))
    mu = np.clip(np.log1p(np.exp(lin)), MIN_MU, np.inf)
    s = U.draws_of(size, "sigma")[keep][:, None]
    slope = U.draws_of(size, "spread_slope")[keep][:, None]
    spread = s * np.exp(slope * (np.clip(mu, *cfg["span"]) - cfg["centre"]))
    rng = np.random.default_rng(20261207)
    z = rng.standard_normal(mu.shape)
    if cfg["skewed"]:
        a = U.draws_of(size, "skew")[keep][:, None]
        d = a / np.sqrt(1 + a**2)
        z = d * np.abs(rng.standard_normal(mu.shape)) + np.sqrt(1 - d**2) * z
    value = (rng.random(mu.shape) < p) * np.exp(mu + spread * z)
    if series == "affected":
        value = value * panel["population"].to_numpy()[None, :]
    recorded = panel[m.TARGET[series]].fill_null(0).to_numpy()
    if series == "affected":
        recorded = recorded * panel["population"].to_numpy()
    iso, year = panel["ISO"].to_numpy(), panel["year"].to_numpy()
    rows = []
    for c in sorted(set(iso)):
        row = {"series": series, "iso": c}
        ok = True
        for w, (a0, a1) in WINDOWS.items():
            sel = np.flatnonzero((iso == c) & (year >= a0) & (year <= a1))
            tot, rec = value[:, sel].sum(1), recorded[sel].sum()
            lo, hi = np.quantile(tot, [0.05, 0.95])
            row |= {
                f"recorded_{w}": rec,
                f"sim_median_{w}": np.median(tot),
                f"sim_mean_{w}": tot.mean(),
                f"percentile_{w}": 100 * ((tot < rec).mean() + 0.5 * (tot == rec).mean()),
                f"pass_{w}": bool(lo <= rec <= hi),
            }
        row["positive_years"] = int((recorded[iso == c] > 0).sum())
        rows.append(row)
    t = pl.DataFrame(rows)
    t.write_csv(OUT / f"record_check_{series}.csv", float_precision=3)
    big = t.filter(pl.col("positive_years") >= 10)
    print(series, "countries with >=10 positive years:", big.height)
    for w in WINDOWS:
        print(
            w,
            "pass share",
            round(big[f"pass_{w}"].mean(), 3),
            "low-tail",
            int((big[f"percentile_{w}"] < 5).sum()),
            "high-tail",
            int((big[f"percentile_{w}"] > 95).sum()),
        )
    print(t.filter(pl.col("iso").is_in(["IND", "VNM"])))
    cover = []
    for c in ("IND", "VNM"):
        out_n = n_years = 0
        for yr in range(1990, 2024):
            sel = np.flatnonzero((iso == c) & (year == yr))
            if len(sel) == 0:
                continue
            lo, hi = np.quantile(value[:, sel].sum(1), [0.125, 0.875])
            n_years += 1
            out_n += int(not (lo <= recorded[sel].sum() <= hi))
        cover.append((c, out_n, n_years))
    print("years outside 75% interval (expected ~25%; zero-years inside by construction when chance is low):", cover)


if __name__ == "__main__":
    main(sys.argv[1])
