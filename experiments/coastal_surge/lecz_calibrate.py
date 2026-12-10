"""
Which DEM cutoff on the Copernicus surface model reproduces CIESIN LECZv3 (MERIT-DEM, bare earth) 2015 totals?
Reads lecz_cells_calibration.parquet (frac<T> for several cutoffs T). Compares, per country with more than 100,000
people in the LECZv3 zone, population below each cutoff with LECZv3's 0-5 m and 0-10 m totals.
Usage: pixi run python experiments/coastal_surge/lecz_calibrate.py
"""

import numpy as np
import pandas as pd
import rasterio

cells = pd.read_parquet("data/processed/coastal_surge/lecz_cells_calibration.parquet")
path = "/vsizip/data/ghsl/GHS_POP_E2015_GLOBE_R2023A_4326_30ss_V1_0.zip/GHS_POP_E2015_GLOBE_R2023A_4326_30ss_V1_0.tif"
with rasterio.open(path) as src:
    pop = src.read(1, out_dtype="float32")
rows, cols = cells.row.to_numpy() - 108, cells.col.to_numpy() + 1
ok = (rows >= 0) & (rows < pop.shape[0]) & (cols < pop.shape[1])
values = np.where(ok, pop[np.clip(rows, 0, pop.shape[0] - 1), np.clip(cols, 0, pop.shape[1] - 1)], 0)
cells["pop"] = np.where(values > 0, values, 0)
fracs = [c for c in cells.columns if c.startswith("frac")]
for c in fracs:
    cells["p" + c[4:]] = cells["pop"] * cells[c]
ours = cells.groupby("iso3")[["p" + c[4:] for c in fracs]].sum()
ref = pd.read_csv("data/processed/coastal_surge/lecz_v3_merit_country_totals.csv")
ref = ref[(ref.population_source == "ghspop") & (ref.year == 2015)].set_index("iso3")
d = ours.join(ref[["pop_0_5m", "pop_le10m"]], how="inner")
big = d[d.pop_le10m > 1e5]
rows_out = []
for c in fracs:
    t = c[4:]
    r10, r5 = big["p" + t] / big.pop_le10m, big["p" + t] / big.pop_0_5m
    rows_out.append(
        {
            "cutoff_m": int(t),
            "median_ratio_vs_10m": r10.median(),
            "share_in_0.75_1.33_vs_10m": r10.between(0.75, 1.33).mean(),
            "total_ratio_vs_10m": big["p" + t].sum() / big.pop_le10m.sum(),
            "corr_vs_10m": np.corrcoef(big["p" + t], big.pop_le10m)[0, 1],
            "median_ratio_vs_5m": r5.median(),
            "share_in_0.75_1.33_vs_5m": r5.between(0.75, 1.33).mean(),
        }
    )
out = pd.DataFrame(rows_out)
out.to_csv("data/processed/coastal_surge/lecz_calibration_2015.csv", index=False)
pd.options.display.float_format = "{:,.2f}".format
print(out.to_string(index=False))
