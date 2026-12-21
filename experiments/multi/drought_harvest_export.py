"""
Cereal losses in drought for the artifact's Drought tab, read from the saved v11c fit (nothing is fitted here).

Per country: the loss of cereal production when sowing and growing season are both at a given drought index (the multiplier of the
country times the shared curves, area plus yield, as in the v11c summary's map), the same along the index, and every harvest 1986-2024
with the recorded deviation from the previous five years beside the model's drought part on the same basis (this year's drought effect
minus kappa times the mean effect of those five years). All figures are converted from ln to per cent of production.
"Typical" is the median over the 173 countries of their own median response, not the shared curve, which came out too large in simulation.

Usage: ``pixi run python -I experiments/multi/drought_harvest_export.py ISO [ISO ...]``
Output: results/2026-12-08-artifact/data/harvest.json (contains FAOSTAT-derived values)
"""

import importlib.util
import json
import os
import sys

from pathlib import Path

import numpy as np
import polars as pl

os.environ["DROUGHT_SAMPLER"] = "corr3"


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


jm = _load("joint_model_corr3", "experiments/drought_structure/joint_model_corr3.py")
b3 = _load("b3_data", "experiments/drought_output/b3_data.py")
FIT = Path("results/2026-12-13-drought-structure/fits_corr3/main.npz")
SEASONS = Path("data/processed/drought_structure/seasons.parquet")
OUT = Path("results/2026-12-08-artifact/data/harvest.json")
LEVELS = (-1.0, -1.5, -2.0)
GRID = np.arange(-2.5, 0.01, 0.125)
SEVERE = -1.5  # a "severely dry" season in the summary


def pct(ln: np.ndarray | float) -> np.ndarray:
    return 100 * np.expm1(ln)


def band(ln: np.ndarray) -> list[float]:
    """Median and 89% range, per cent of production."""
    return [round(float(v), 2) for v in pct(np.quantile(ln, [0.5, 0.055, 0.945]))]


def fao(element: str) -> pl.DataFrame:
    x = b3.data.read_fao("Production_Crops_Livestock", ["Cereals, primary"], element)
    return x.select(
        "ISO",
        pl.col("Year").alias("year"),
        pl.col("Flag").alias(f"flag_{element[:4]}"),
        pl.col("Value").alias(f"value_{element[:4]}"),
    )


def main(wanted: list[str]) -> None:
    d = jm.load("crop")
    p = dict(np.load(FIT))
    iso = list(d["iso"])
    rows = d["rows"].join(fao("Production"), on=["ISO", "year"], how="left", maintain_order="left")
    rows = rows.join(fao("Area harvested"), on=["ISO", "year"], how="left", maintain_order="left")
    seasons = pl.read_parquet(SEASONS)
    points = np.concatenate([np.array(LEVELS), GRID])
    shape = {k: jm.response(p, k, points) for k in jm.KINDS}
    medians = np.array(
        [np.median(sum(p[f"mult_{k}"][:, [i]] * shape[k] for k in jm.KINDS), axis=0) for i in range(len(iso))]
    )
    typical = np.median(medians, axis=0)
    out = {"typical": {"levels": [round(float(v), 2) for v in pct(typical[: len(LEVELS)])], "curve": [round(float(v), 2) for v in pct(typical[len(LEVELS) :])]},
           "levels": LEVELS, "x": GRID.tolist(), "n_countries": len(iso), "n_harvests": rows.height, "countries": {}}  # fmt: skip
    for c in wanted:
        i = iso.index(c)
        sel = np.flatnonzero(d["idx"] == i)
        r = rows[sel]
        by = {k: p[f"mult_{k}"][:, [i]] * shape[k] for k in jm.KINDS}
        both = sum(by.values())
        now, lag = jm.effects(p, d["x"][sel], d["idx"][sel], d["cov"])
        net = now.sum(2) - p["kappa"][:, None] * lag.sum(2)
        season = seasons.filter(pl.col("ISO") == c).to_dicts()[0]
        recent = r.filter(pl.col("year") >= 2020)["value_Prod"]
        official = ((r["flag_Prod"] == "A") & (r["flag_Area"] == "A")).to_list()
        out["countries"][c] = {
            "crop": season["main_cereal"], "sow": season["sow"], "harvest": season["harvest"],
            "severe_seasons": int((r["grow_crop"] < SEVERE).sum()), "driest": round(float(r["grow_crop"].min()), 2),
            "rank": int((medians[:, 2] < medians[i, 2]).sum()) + 1,
            "production": float(recent.mean()), "production_years": [2020, int(r["year"].max())],
            "levels": [band(both[:, j]) for j in range(len(LEVELS))],
            "area": band(by["area"][:, 2]), "yield": band(by["yield"][:, 2]),
            "curve": [band(both[:, len(LEVELS) + j]) for j in range(len(GRID))],
            "years": [
                {"year": y, "recorded": round(float(pct(v)), 1), "drought": band(net[:, j]), "sowing": round(s, 2), "growing": round(g, 2), "official": o}
                for j, (y, v, s, g, o) in enumerate(zip(r["year"], r["d_prod"], r["pre_crop"], r["grow_crop"], official, strict=True))
            ],
        }  # fmt: skip
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf8")
    print("wrote", OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1:])
