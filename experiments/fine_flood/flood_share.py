"""
Flood share of recorded hydro damage per country, shrunk toward the regional share (task 9 Dec b, part 1).

Hydro damage in the damage model = Flood + Storm + Mass movement (wet) (``Total_Damage_Adjusted``, thousand US$, priced
events only). Share_c = flood damage / hydro damage of country c, 1981-2023. Shrunk share =
(n_c x share_c + K x regional share) / (n_c + K), n_c = priced hydro events in the country, K = prior weight in events
(default 10: a country with 10 priced events gets half weight on its own record). The 89% range resamples a country's
priced events with replacement (4,000 draws; the regional share is recomputed from the resampled events each draw).

Usage: ``pixi run python experiments/fine_flood/flood_share.py``  ->  results/2026-12-08-fine-flood/flood_share.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

from climate_risk.data_functions.emdat_processing import load_emdat_events

REGION = (
    sys.argv[sys.argv.index("--region") + 1] if "--region" in sys.argv else "sea"
)  # "nafr": North Africa and Iberia (10 Dec), own regional mean
ISOS = (
    ["MAR", "DZA", "TUN", "LBY", "EGY", "SDN", "ESP", "PRT"]
    if REGION == "nafr"
    else ["LAO", "KHM", "VNM", "THA", "MMR", "MYS", "IDN", "PHL", "TLS"]
)
TYPES = ["Flood", "Storm", "Mass movement (wet)"]
FIRST, LAST = 1981, 2023
K_MAIN, K_SENS = 10.0, (0.0, 5.0, 20.0)
DRAWS = 4000
Z89 = 1.598
SEED = 20261209
OUT = Path(f"results/2026-12-08-fine-flood/flood_share{'_nafr' if REGION == 'nafr' else ''}.csv")


def shrink(flood: float, hydro: float, n: int, regional: float, k: float) -> float:
    """Weighted mix of a country's raw share and the regional share (raw share counts as ``n`` events)."""
    raw = flood / hydro if hydro > 0 else regional
    return float((n * raw + k * regional) / (n + k)) if n + k > 0 else regional


def main() -> None:
    events = (
        load_emdat_events(Path("data"))
        .filter(
            pl.col("ISO").is_in(ISOS)
            & pl.col("Disaster Type").is_in(TYPES)
            & pl.col("date").dt.year().is_between(FIRST, LAST)
            & pl.col("Total_Damage_Adjusted").is_not_null()
        )
        .select("ISO", "Disaster Type", pl.col("Total_Damage_Adjusted").alias("damage"))
    )
    data = {}
    for iso in ISOS:
        sub = events.filter(pl.col("ISO") == iso)
        data[iso] = (
            sub["damage"].to_numpy().astype(float),
            (sub["Disaster Type"] == "Flood").to_numpy(),
        )
    flood_all = sum(d[0][d[1]].sum() for d in data.values())
    hydro_all = sum(d[0].sum() for d in data.values())
    regional = flood_all / hydro_all

    rng = np.random.default_rng(SEED)
    boot = {iso: np.zeros((DRAWS, 2)) for iso in ISOS}  # flood, hydro damage per draw
    for iso, (damage, is_flood) in data.items():
        n = len(damage)
        if n == 0:
            continue
        pick = rng.integers(0, n, size=(DRAWS, n))
        boot[iso][:, 0] = np.where(is_flood[pick], damage[pick], 0.0).sum(axis=1)
        boot[iso][:, 1] = damage[pick].sum(axis=1)
    regional_draws = sum(b[:, 0] for b in boot.values()) / sum(b[:, 1] for b in boot.values())

    rows, saved = [], {}
    for iso in ISOS:
        damage, is_flood = data[iso]
        n = len(damage)
        flood, hydro = float(damage[is_flood].sum()), float(damage.sum())
        row = {
            "ISO": iso,
            "priced_events": n,
            "priced_flood_events": int(is_flood.sum()),
            "flood_damage_busd": flood / 1e6,
            "hydro_damage_busd": hydro / 1e6,
            "raw_share": flood / hydro if hydro > 0 else np.nan,
            "regional_share": regional,
        }
        for k in (K_MAIN, *K_SENS):
            row[f"shrunk_share_k{k:g}"] = shrink(flood, hydro, n, regional, k)
        draws = np.array(
            [
                shrink(boot[iso][d, 0], boot[iso][d, 1], n, regional_draws[d], K_MAIN) if n else regional_draws[d]
                for d in range(DRAWS)
            ]
        )
        row["shrunk_lb89"], row["shrunk_ub89"] = np.quantile(draws, [0.055, 0.945])
        saved[iso] = draws
        rows.append(row)
    table = pl.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(OUT)
    np.savez(Path(f"data/processed/fine_flood/flood_share_draws{'_nafr' if REGION == 'nafr' else ''}.npz"), **saved)
    with pl.Config(tbl_rows=20, tbl_cols=20, float_precision=2):
        print(
            table.select(
                "ISO",
                "priced_events",
                "priced_flood_events",
                "raw_share",
                "shrunk_share_k10",
                "shrunk_lb89",
                "shrunk_ub89",
                "shrunk_share_k5",
                "shrunk_share_k20",
            )
        )
    print("regional share", round(regional, 3), "range", np.quantile(regional_draws, [0.055, 0.945]).round(3))


if __name__ == "__main__":
    main()
