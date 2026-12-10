"""
JRC / Copernicus EMS global river flood hazard maps as an annual inundation chance on the 250 m country grids (fix 4, 9 Dec 2026).

Source: ``data/raw/jrc_flood_hazard/RP{10,20,50,75,100,200,500}/*_depth.tif`` (3 arc-second flood depth, metres; licence and citation in
``LICENCE_AND_CITATION.txt``; never committed). A 250 m pixel counts as flooded at return period T when at least half of its area has depth
above 5 cm (average of the 90 m flooded flag). Annual chance = 1 / (smallest T at which the pixel is flooded): "flooded at T means the annual
chance is at least 1/T", so this is a lower bound; pixels flooded at no return period get 0 (chance below 0.2%). It covers rivers above a
minimum catchment size only: small-stream flash floods and pluvial (surface-water) flooding are missing, and so are flood defences.

Cross-check against the satellite probability (``abs_prob_v2.py``): Spearman rank correlation on a sample of pixels (all, districts observed by
a footprint, districts filled by the pooled model), and agreement in the top decile (share of the satellite top decile that JRC flags
as flooded at RP100, against the share elsewhere).

Usage: ``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/jrc_hazard.py [ISO ...]``
Output: data/processed/fine_flood/jrc_probability_<iso>.npz; results/2026-12-08-fine-flood/jrc-crosscheck.csv
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

JRC = Path("data/raw/jrc_flood_hazard")
OUT = Path("data/processed/fine_flood")
RPS = (10, 20, 50, 75, 100, 200, 500)
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""  # suffix of the abs_prob_v2 files to read
THRESHOLD_M, MIN_FRACTION = 0.05, 0.5


def flooded_fraction(rp, ox, oy, shape):
    """Share of each 250 m pixel's area with depth above THRESHOLD_M at return period rp (0 where the maps have no depth)."""
    transform = rasterio.Affine(c.STEP, 0, ox, 0, -c.STEP, oy)
    dst = np.zeros(shape, dtype="float32")
    west, north = ox, oy
    east, south = ox + shape[1] * c.STEP, oy - shape[0] * c.STEP
    for path in sorted((JRC / f"RP{rp}").glob("*_depth.tif")):
        with rasterio.open(path) as src:
            b = src.bounds
            if b.right <= west or b.left >= east or b.top <= south or b.bottom >= north:
                continue
            window = (
                from_bounds(
                    max(west, b.left), max(south, b.bottom), min(east, b.right), min(north, b.top), src.transform
                )
                .round_offsets()
                .round_lengths()
            )
            depth = src.read(1, window=window, masked=True).filled(0)
            flag = (depth > THRESHOLD_M).astype("float32")
            part = np.zeros(shape, dtype="float32")
            reproject(
                flag,
                part,
                src_transform=src.window_transform(window),
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=src.crs,
                resampling=Resampling.average,
            )
            dst = np.maximum(dst, part)
    return dst


def main() -> None:
    args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] != "--tag"]
    isos = args or ["LAO", "KHM", "VNM", "THA"]
    rows = []
    rng = np.random.default_rng(20261209)
    for iso in isos:
        v2 = np.load(OUT / f"flood_probability_v2_{iso.lower()}{TAG}.npz")
        ox, oy = v2["origin"]
        p_sat, status = v2["p_median"], v2["status"]
        shape = p_sat.shape
        first = np.full(shape, np.inf, dtype="float32")
        for rp in RPS:
            hit = flooded_fraction(rp, ox, oy, shape) >= MIN_FRACTION
            first = np.where(hit & np.isinf(first), rp, first)
        p_jrc = np.where(np.isfinite(first), 1.0 / np.where(np.isfinite(first), first, 1.0), 0.0).astype("float32")
        p_jrc = np.where(np.isfinite(p_sat), p_jrc, np.nan).astype("float32")
        np.savez_compressed(
            OUT / f"jrc_probability_{iso.lower()}{TAG}.npz",
            origin=np.array([ox, oy]),
            step=c.STEP,
            p_jrc=p_jrc,
            first_rp=np.where(np.isfinite(first), first, 0).astype("int16"),
            note="annual chance >= 1/T from JRC river flood hazard maps (lower bound; rivers above a minimum catchment only)",
        )
        ok = np.isfinite(p_sat) & np.isfinite(p_jrc)
        flat = np.flatnonzero(ok.ravel())
        samp = rng.choice(flat, min(len(flat), 2_000_000), replace=False)
        ps, pj, st = p_sat.ravel()[samp], p_jrc.ravel()[samp], status.ravel()[samp]
        top = ps >= np.quantile(ps, 0.9)
        for label, m in (
            ("all", np.ones_like(top)),
            ("districts observed by footprints", st == 1),
            ("districts filled by pooled model", st == 2),
        ):
            if m.sum() < 1000:
                continue
            rho = spearmanr(ps[m], pj[m])[0]
            t = m & top
            rows.append(
                dict(
                    iso=iso,
                    subset=label,
                    pixels=int(m.sum()),
                    spearman=float(rho),
                    jrc_flooded_rp100_in_sat_top_decile=float((pj[t] >= 0.01).mean()) if t.sum() else np.nan,
                    jrc_flooded_rp100_elsewhere=float((pj[m & ~top] >= 0.01).mean()),
                    jrc_share_flooded_any_rp=float((pj[m] > 0).mean()),
                )
            )
        print(iso, [r for r in rows if r["iso"] == iso][0], flush=True)
        pd.DataFrame(rows).to_csv(c.RESULTS / f"jrc-crosscheck{TAG}.csv", index=False)


if __name__ == "__main__":
    main()
