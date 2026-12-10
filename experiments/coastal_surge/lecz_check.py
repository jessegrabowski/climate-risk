"""
Population inside our LECZ per country (GHS-POP R2023A, 30 arc-second) against CIESIN LECZv3 (MERIT-DEM, GHS-POP).

Usage: pixi run python experiments/coastal_surge/lecz_check.py test|global [epoch]
Pass rule (task 2026-12-08c, Part 1.3): correlation across countries >= 0.9 and median ratio 0.75-1.33 at 10 m, 2015.
"""

import sys

import numpy as np
import pandas as pd
import rasterio

mode = sys.argv[1]
epoch = int(sys.argv[2]) if len(sys.argv) > 2 else 2015
cells = pd.read_parquet(f"data/processed/coastal_surge/lecz_cells_{mode}.parquet")
path = f"/vsizip/data/ghsl/GHS_POP_E{epoch}_GLOBE_R2023A_4326_30ss_V1_0.zip/GHS_POP_E{epoch}_GLOBE_R2023A_4326_30ss_V1_0.tif"
with rasterio.open(path) as src:
    # GHS-POP grid: 21384 x 43202 cells of 30 arc-seconds, upper left corner (180.0079 W, 89.0996 N). Our cell grid is
    # anchored at (180 W, 90 N), so our (row, col) is GHSL (row - 108, col + 1) to within 0.05 cell.
    assert (
        src.shape == (21384, 43202)
        and abs(src.transform.c + 180.00792) < 1e-4
        and abs(src.transform.f - 89.09958) < 1e-4
    )
    pop = src.read(1, out_dtype="float32")
rows, cols = cells.row.to_numpy() - 108, cells.col.to_numpy() + 1
ok = (rows >= 0) & (rows < pop.shape[0]) & (cols < pop.shape[1])
values = np.where(ok, pop[np.clip(rows, 0, pop.shape[0] - 1), np.clip(cols, 0, pop.shape[1] - 1)], 0)
cells["pop"] = np.where(values > 0, values, 0)
cells["pop10"] = cells["pop"] * cells.frac10
cells["pop5"] = cells["pop"] * cells.frac5
ours = cells.groupby("iso3")[["pop10", "pop5"]].sum()
ref = pd.read_csv("data/processed/coastal_surge/lecz_v3_merit_country_totals.csv")
ref = ref[(ref.population_source == "ghspop") & (ref.year == epoch)].set_index("iso3")
out = ours.join(ref[["pop_0_5m", "pop_le10m"]], how="inner").rename(
    columns={"pop_le10m": "lecz10", "pop_0_5m": "lecz5"}
)
out["ratio10"] = out.pop10 / out.lecz10
out["ratio5"] = out.pop5 / out.lecz5
out.to_csv(f"data/processed/coastal_surge/lecz_check_{mode}_{epoch}.csv")
pd.options.display.float_format = "{:,.2f}".format
print(out.loc[[c for c in ["VNM", "BGD", "NLD", "LAO"] if c in out.index]].to_string())
big = out[out.lecz10 > 1e5]
print("countries", len(out), "with >100k in LECZv3:", len(big))
print(
    "corr (log) all",
    np.corrcoef(np.log1p(out.pop10), np.log1p(out.lecz10))[0, 1],
    " corr (level) big",
    np.corrcoef(big.pop10, big.lecz10)[0, 1],
)
print(
    "median ratio 10 m",
    big.ratio10.median(),
    " 5 m",
    big.ratio5.median(),
    " total ours/ref",
    out.pop10.sum() / out.lecz10.sum(),
)
