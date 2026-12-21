"""
Flood share of recorded flood, storm and wet landslide damage, global version (Jan's choice, 21 Dec 2026; tested in flood_share_rule_test.py).

share_c = (n_c x own share + 10 x regional average) / (n_c + 10), n_c = events with a damage figure, 1981-2023. Region = UN subregion. The regional
average counts each country with weight n_c / (n_c + 10), so one very large event cannot set it. The 89% range resamples every country's events.
Usage: ``pixi run python -I experiments/fine_flood/flood_share_global.py``  ->  results/2026-12-08-fine-flood/flood_share_global.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

from climate_risk.data_functions.emdat_processing import load_emdat_events

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

K, DRAWS, SEED = 10.0, 4000, 20261221


def main() -> None:
    ev = load_emdat_events(Path("data")).filter(
        pl.col("Disaster Type").is_in(["Flood", "Storm", "Mass movement (wet)"])
        & pl.col("date").dt.year().is_between(1981, 2023)
        & (pl.col("Total_Damage_Adjusted") > 0)
    )
    isos, country = np.unique(ev["ISO"].to_numpy(), return_inverse=True)
    region_of = dict(zip(ev["ISO"], ev["Subregion"], strict=True))
    regions, region = np.unique([region_of[i] for i in isos], return_inverse=True)
    damage, flood = ev["Total_Damage_Adjusted"].to_numpy().astype(float), ev["Disaster Type"].to_numpy() == "Flood"
    n = np.bincount(country)
    weight = n / (n + K)

    def estimate(raw):
        average = (np.bincount(region, weight * raw) / np.bincount(region, weight))[region]
        return (n * raw + K * average) / (n + K), average

    raw = np.bincount(country, damage * flood) / np.bincount(country, damage)
    share, average = estimate(raw)
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(country == k) for k in range(len(isos))]
    draws = np.empty((DRAWS, len(isos)))
    for r in range(DRAWS):
        pick = np.concatenate([m[rng.integers(0, len(m), len(m))] for m in members])
        who = np.repeat(np.arange(len(isos)), n)
        draws[r] = estimate(np.bincount(who, damage[pick] * flood[pick]) / np.bincount(who, damage[pick]))[0]
    lo, hi = np.quantile(draws, [0.055, 0.945], axis=0)
    table = pl.DataFrame(dict(ISO=isos, region=regions[region], priced_events=n, priced_flood_events=np.bincount(country, flood).astype(int), raw_share=raw, regional_share=average, shrunk_share_k10=share, shrunk_lb89=lo, shrunk_ub89=hi))  # fmt: skip
    table.write_csv(c.RESULTS / "flood_share_global.csv")
    with pl.Config(tbl_rows=20, tbl_cols=12, float_precision=3, tbl_width_chars=160):
        print(table.filter(pl.col("ISO").is_in(["IND", "PAK", "TCD", "BFA", "BDI", "MAR", "VNM"])))


if __name__ == "__main__":
    main()
