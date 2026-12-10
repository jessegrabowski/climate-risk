"""
Per-pixel population (exposure) on the 250 m grid for LAO, KHM, VNM, THA, and the finished within-district pixel share (9 Dec 2026).

Only the GHS-POP 2020 raster already on disk (30 arcsecond, ~1 km, ``data/ghsl``) is used, so a 250 m pixel carries no information beyond its
1 km cell: each cell's people are split evenly over the usable 250 m pixels whose centre lies in it, then each district is scaled so its pixels
sum to the district's GHS-POP 2020 total (``district_shares.csv``; this removes the edge cells that lie partly outside the country). Pixel
share of its district's loss = people x terrain index / sum over the district of (people x terrain index), with the terrain index from
``four_country_map.py``. Shares only, no money; the district share and the national total are applied separately.
Usage: ``systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0 pixi run python experiments/fine_flood/pixel_exposure.py``
Output: data/processed/fine_flood/pixel_exposure_<iso>.npz (district, population, loss_share_in_district, origin, step)
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk.data.gadm import load_units_in_country
from climate_risk.data.ghsl import population_raster

OUT = Path("data/processed/fine_flood")


def main() -> None:
    shares = pd.read_csv(c.RESULTS / "district_shares.csv")
    uri = population_raster(2020, c.CACHE)
    for iso in ("LAO", "KHM", "VNM", "THA"):
        z = np.load(OUT / f"pixel_index_{iso.lower()}.npz")
        district, index, (ox, oy) = z["district"], z["index"], z["origin"]
        shape = district.shape
        usable = np.isfinite(index) & (district > 0)
        with rasterio.open(uri) as src:
            west, north = ox, oy
            east, south = ox + shape[1] * c.STEP, oy - shape[0] * c.STEP
            window = (
                from_bounds(west - 0.02, south - 0.02, east + 0.02, north + 0.02, src.transform)
                .round_offsets()
                .round_lengths()
            )
            people = src.read(1, window=window, masked=True).filled(0).astype("float64")
            origin = src.window_transform(window)
        lat = oy - (np.arange(shape[0]) + 0.5) * c.STEP
        lon = ox + (np.arange(shape[1]) + 0.5) * c.STEP
        r = np.floor((origin.f - lat) / abs(origin.e)).astype(np.int32)
        col = np.floor((lon - origin.c) / origin.a).astype(np.int32)
        r, col = np.clip(r, 0, people.shape[0] - 1), np.clip(col, 0, people.shape[1] - 1)
        cell = (r[:, None] * people.shape[1] + col[None, :]).astype(np.int32)
        n_in_cell = np.bincount(cell[usable], minlength=people.size)
        pixel_people = np.where(usable, people.ravel()[cell] / np.maximum(n_in_cell[cell], 1), 0.0)
        del cell
        adm2 = load_units_in_country(iso, 2, c.CACHE)
        target = shares.set_index("gid")["pop2020"].reindex(adm2["gid"].to_numpy()).to_numpy()
        have = np.bincount(district[usable], weights=pixel_people[usable], minlength=len(adm2) + 1)[1:]
        scale = np.where(have > 0, target / np.maximum(have, 1e-12), 0.0)
        pixel_people = pixel_people * np.concatenate([[0.0], scale])[district]
        exposure_weight = np.where(usable, pixel_people * np.nan_to_num(index), 0.0)
        total = np.bincount(district[usable], weights=exposure_weight[usable], minlength=len(adm2) + 1)
        # districts with no people (or no usable pixels) fall back to the terrain index alone
        fallback = np.where(usable, np.nan_to_num(index), 0.0)
        fallback_total = np.bincount(district[usable], weights=fallback[usable], minlength=len(adm2) + 1)
        share = np.where(
            total[district] > 0,
            exposure_weight / np.maximum(total[district], 1e-300),
            fallback / np.maximum(fallback_total[district], 1e-300),
        )
        share = np.where(usable, share, np.nan).astype("float32")
        np.savez_compressed(
            OUT / f"pixel_exposure_{iso.lower()}.npz",
            district=district,
            population=pixel_people.astype("float32").reshape(shape),
            loss_share_in_district=share.reshape(shape) if share.ndim == 1 else share,
            origin=np.array([ox, oy]),
            step=c.STEP,
        )
        check = np.bincount(district[usable], weights=np.nan_to_num(share)[usable], minlength=len(adm2) + 1)[1:]
        print(
            iso,
            "people",
            int(pixel_people.sum()),
            "vs district total",
            int(np.nansum(target)),
            "districts with shares summing to 1:",
            int((np.abs(check - 1) < 1e-4).sum()),
            "of",
            len(adm2),
            "no-population districts",
            int((total[1:] <= 0).sum()),
            "share of people in pixels above terrain index 2:",
            round(float(pixel_people[usable & (np.nan_to_num(index) > 2)].sum() / pixel_people.sum()), 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
