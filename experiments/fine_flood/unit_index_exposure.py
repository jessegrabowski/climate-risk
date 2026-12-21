"""
Pixel index and per-pixel exposure for the stage 3 units (10 Dec 2026): MMR, MYS, PHL, TLS and the five Indonesian island groups; also the North Africa and Iberia units (MAR, TUN, EGY, DZA_W/E, LBY_W/E, SDN_N/S, ESP_MAIN, ESP_CAN, PRT_MAIN, PRT_MAD, PRT_AZO)
IDN_SUM, IDN_KAL, IDN_SUL, IDN_JAV, IDN_PAP (boxes in ``data/processed/fine_flood/country_boxes.json``).
Same rules as ``four_country_map.py`` (index) and ``pixel_exposure.py`` (people), in one script:

* terrain index: weight exp(b z), z = (log(1+HAND) - 4.327) / 1.596 (Laos mean and SD, rounded to 3 decimals), b = the Laos HAND-only coefficient;
  index = weight / district mean weight;
* people: GHS-POP 2020 (30 arcsecond) split evenly over the 250 m pixels in each cell, each district scaled to its ``district_shares.csv`` pop2020;
* pixel share of its district's loss = people x index / district sum.
Districts (GADM level 2, ids = position in ``load_units_in_country(iso, 2)``) are assigned to exactly one unit of their country by the unit box
containing the district's representative point, so overlapping unit boxes never count a pixel twice (units of a single-box country keep all districts).
Output: data/processed/fine_flood/pixel_index_<unit>.npz and pixel_exposure_<unit>.npz (same keys as the four-country files).

Usage: ``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/unit_index_exposure.py TLS MMR ...``
"""

import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import rasterio

from rasterio.features import rasterize
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk.data.gadm import load_units_in_country
from climate_risk.data.ghsl import population_raster

OUT = Path("data/processed/fine_flood")
HAND_MEAN, HAND_SD = 4.327, 1.596


def assigned(unit: str, adm2, boxes, extent=None) -> np.ndarray:
    """Boolean per district: does this unit own it."""
    iso = unit.split("_")[0]
    if (
        "_U" in unit
    ):  # automatic unit (map_gate.split_units): districts labelled by landmass, kept when their representative point lies on the unit's grid
        lab = pd.read_csv(c.RESULTS / f"auto_units_{iso}.csv").set_index("gid")["unit"]
        pts = adm2.geometry.representative_point()
        w, s, e, n = extent
        inside = np.array([w <= p.x <= e and s <= p.y <= n for p in pts])
        own = (adm2["gid"].map(lab).to_numpy() == unit) & inside
        print(
            unit,
            "districts owned",
            int(own.sum()),
            "; labelled but off the grid",
            int(((adm2["gid"].map(lab).to_numpy() == unit) & ~inside).sum()),
            flush=True,
        )
        return own
    if unit == iso:  # single-box country keeps every district
        return np.ones(len(adm2), dtype=bool)
    pts = adm2.geometry.representative_point()
    owner = np.full(len(adm2), "", dtype=object)
    for u in [
        k for k in boxes if k.startswith(iso + "_")
    ]:  # first unit (in file order) whose box holds the district's point wins
        w, s, e, n = boxes[u]
        inside = np.array([w <= p.x <= e and s <= p.y <= n for p in pts])
        owner = np.where((owner == "") & inside, u, owner)
    print(
        unit,
        "districts owned",
        int((owner == unit).sum()),
        "of",
        len(adm2),
        "; owned by no unit",
        int((owner == "").sum()),
        flush=True,
    )
    return owner == unit


def main(units: list[str]) -> None:
    boxes = json.load(open(OUT / "country_boxes.json"))
    coef = pl.read_csv(c.RESULTS / "fine-flood-coefficients-2026-12-08.csv").filter(pl.col("model") == "hand_only")
    beta = float(coef["coef"][0])
    shares = pd.concat(
        [
            pd.read_csv(c.RESULTS / n)
            for n in ("district_shares.csv", "district_shares_nafr.csv", "district_shares_outlook.csv")
            if (c.RESULTS / n).exists()
        ]
    ).set_index("gid")
    uri = population_raster(2020, c.CACHE)
    for unit in units:
        iso = unit.split("_")[0]
        z = np.load(OUT / f"{unit.lower()}_terrain_250m.npz")
        ox, oy = (float(v) for v in z["origin"])
        hand = z["hand_m"]
        shape = hand.shape
        transform = rasterio.Affine(c.STEP, 0, ox, 0, -c.STEP, oy)
        adm2 = load_units_in_country(iso, c.district_level(iso), c.CACHE).reset_index(drop=True)
        own = assigned(unit, adm2, boxes, (ox, oy - shape[0] * c.STEP, ox + shape[1] * c.STEP, oy))
        district = rasterize(
            [(g, i + 1) for i, g in enumerate(adm2.geometry) if own[i]],
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype="int16",
        )
        usable = (district > 0) & np.isfinite(hand)
        zscore = (np.log1p(np.clip(np.where(usable, hand, np.nan), 0, None)) - HAND_MEAN) / HAND_SD
        weight = np.where(usable, np.exp(beta * zscore), 0.0).astype("float32")
        del zscore, hand
        n_d = len(adm2) + 1
        wsum = np.bincount(district[usable], weights=weight[usable], minlength=n_d)
        count = np.bincount(district[usable], minlength=n_d)
        index = np.where(usable, weight / np.maximum(wsum[district], 1e-300) * count[district], np.nan).astype(
            "float32"
        )
        del weight
        np.savez_compressed(
            OUT / f"pixel_index_{unit.lower()}.npz",
            district=district,
            index=index,
            origin=np.array([ox, oy]),
            step=c.STEP,
        )
        print(unit, "usable pixels", int(usable.sum()), "districts with pixels", int((count[1:] > 0).sum()), flush=True)
        # people
        with rasterio.open(uri) as src:
            east, south = ox + shape[1] * c.STEP, oy - shape[0] * c.STEP
            window = (
                from_bounds(ox - 0.02, south - 0.02, east + 0.02, oy + 0.02, src.transform)
                .round_offsets()
                .round_lengths()
            )
            people = src.read(1, window=window, masked=True).filled(0).astype("float64")
            origin = src.window_transform(window)
        lat = oy - (np.arange(shape[0]) + 0.5) * c.STEP
        lon = ox + (np.arange(shape[1]) + 0.5) * c.STEP
        r = np.clip(np.floor((origin.f - lat) / abs(origin.e)).astype(np.int32), 0, people.shape[0] - 1)
        col = np.clip(np.floor((lon - origin.c) / origin.a).astype(np.int32), 0, people.shape[1] - 1)
        cell = (r[:, None] * people.shape[1] + col[None, :]).astype(np.int32)
        n_in_cell = np.bincount(cell[usable], minlength=people.size)
        pixel_people = np.where(usable, people.ravel()[cell] / np.maximum(n_in_cell[cell], 1), 0.0).astype("float32")
        del cell, n_in_cell, people
        target = shares["pop2020"].reindex(adm2["gid"].to_numpy()).to_numpy()
        target = np.where(own, target, 0.0)
        have = np.bincount(district[usable], weights=pixel_people[usable], minlength=n_d)[1:]
        scale = np.where(have > 0, target / np.maximum(have, 1e-12), 0.0)
        pixel_people = (pixel_people * np.concatenate([[0.0], scale])[district]).astype("float32")
        expo = np.where(usable, pixel_people * np.nan_to_num(index), 0.0)
        total = np.bincount(district[usable], weights=expo[usable], minlength=n_d)
        fallback = np.where(usable, np.nan_to_num(index), 0.0)
        ftotal = np.bincount(district[usable], weights=fallback[usable], minlength=n_d)
        share = np.where(
            total[district] > 0,
            expo / np.maximum(total[district], 1e-300),
            fallback / np.maximum(ftotal[district], 1e-300),
        )
        share = np.where(usable, share, np.nan).astype("float32")
        np.savez_compressed(
            OUT / f"pixel_exposure_{unit.lower()}.npz",
            district=district,
            population=pixel_people,
            loss_share_in_district=share,
            origin=np.array([ox, oy]),
            step=c.STEP,
        )
        check = np.bincount(district[usable], weights=np.nan_to_num(share)[usable], minlength=n_d)[1:]
        mine = count[1:] > 0
        print(
            unit,
            "people",
            int(pixel_people.sum()),
            "vs owned districts total",
            int(np.nansum(target)),
            "; districts with shares summing to 1:",
            int((np.abs(check[mine] - 1) < 1e-4).sum()),
            "of",
            int(mine.sum()),
            "; no-population districts",
            int((total[1:][mine] <= 0).sum()),
            flush=True,
        )
        del index, share, expo, fallback, pixel_people, district, usable


if __name__ == "__main__":
    main(sys.argv[1:])
