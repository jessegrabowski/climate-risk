"""
Country-level predictors for the pooling test (10 Dec 2026), written to results/2026-12-08-fine-flood/country_predictors.csv:
  ln_annual_precip : log of mean annual precipitation 1991-2020 (GPCC, mm per year), the aridity proxy (substitute for an aridity index or climate zone, which are not on disk)
  ln_gdp_pc        : mean log GDP per head 2000-2018 from the climate_risk panel (proxy for flood defences and reporting)
  view_share       : share of footprint events that actually observe a district (n_obs / n_events, mean over districts in use), the cloud/clear-view proxy
                     (substitute for MODIS cloud frequency, which is not on disk; it is built from the same footprints, so it also reflects how many events the country has)
Usage: ``pixi run python -I experiments/fine_flood/country_predictors.py``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk.replication_data import create_replication_data

UNITS = {
    "LAO": ["LAO"],
    "KHM": ["KHM"],
    "VNM": ["VNM"],
    "THA": ["THA"],
    "MMR": ["MMR"],
    "MYS": ["MYS"],
    "PHL": ["PHL"],
    "IDN": ["IDN_SUM", "IDN_KAL", "IDN_SUL", "IDN_JAV", "IDN_PAP"],
    "MAR": ["MAR"],
    "TUN": ["TUN"],
    "ESP": ["ESP_MAIN", "ESP_CAN"],
    "PRT": ["PRT_MAIN", "PRT_MAD"],
    "EGY": ["EGY"],
    "DZA": ["DZA_W", "DZA_E"],
    "SDN": ["SDN_N", "SDN_S"],
}


def main() -> None:
    g = pl.read_parquet("data/gpcc__coverage=1891-2025__precision=float64__repaired_iso=True.parquet").with_columns(
        pl.col("time").dt.year().alias("y")
    )
    precip = (
        g.filter(pl.col("y").is_between(1991, 2020))
        .group_by("country_code")
        .agg((pl.col("precip").mean() * 12).alias("annual"))
        .to_dict(as_series=False)
    )
    precip = dict(zip(precip["country_code"], precip["annual"]))
    panel = (
        create_replication_data(Path("data"))
        .filter(pl.col("date").dt.year().is_between(2000, 2018))
        .group_by("ISO")
        .agg(pl.col("ln_gdp_pc").mean().alias("g"))
        .to_dict(as_series=False)
    )
    gdp = dict(zip(panel["ISO"], panel["g"]))
    rows = []
    for iso, units in UNITS.items():
        num = den = 0.0
        for u in units:
            t = np.load(c.CACHE / "processed" / "fine_flood" / f"abs2_tables_{u.lower()}.npz", allow_pickle=True)
            use = np.asarray(t["use_d"])[1:] > 0
            share = np.asarray(t["n_obs"])[1:][use] / max(int(t["n_events"]), 1)
            num += float(share.sum())
            den += float(use.sum())
        rows.append(
            dict(iso=iso, ln_annual_precip=float(np.log(precip[iso])), ln_gdp_pc=float(gdp[iso]), view_share=num / den)
        )
        print(rows[-1], flush=True)
    pl.DataFrame(rows).write_csv(c.RESULTS / "country_predictors.csv")


if __name__ == "__main__":
    main()
