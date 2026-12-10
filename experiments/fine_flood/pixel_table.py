"""
Step B of the fine-flood test (task 8 Dec b): the pixel-event table on the Global Flood Database's 250 m grid over Laos.

Rows are (event, pixel) pairs for every footprint with at least ``coverage.MIN_PIXELS`` flooded Laos pixels. A pixel is
kept when it lies inside Laos, is not permanent water (``jrc_perm_water``), and was observed in that event (``clear_views``
above zero and a flooded value that is not missing); an unobserved pixel is not "dry" and is left out. Flooded pixels are
all kept up to CAP_POSITIVE per event (a uniform random draw beyond that); not-flooded pixels are drawn uniformly at
NEGATIVES_PER_POSITIVE per flooded pixel, up to CAP_NEGATIVE. The draw rate differs between events, so the models carry an
event intercept. AUC is unaffected by the draw.

Pixel predictors (one value per pixel, shared by all events): HAND, elevation, slope and upstream area from
``hand.py``, distance to the nearest HydroRIVERS reach (widened: ``include_medium=True``) and the ADM2 district.

Usage: ``pixi run python experiments/fine_flood/pixel_table.py``
Output: data/processed/fine_flood/{pixels,pixel_events}.npz (gitignored) and results/2026-12-08-fine-flood/pixel_table.md
"""

import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from scipy.ndimage import distance_transform_edt

from climate_risk.data_functions.rivers_data_loader import load_rivers_data

OUT = Path("data/processed/fine_flood")
MIN_PIXELS = 10
CAP_POSITIVE, CAP_NEGATIVE, NEGATIVES_PER_POSITIVE = 150_000, 300_000, 10
SEED = 20261208
METRES_PER_DEGREE = 111_320.0


def main() -> None:
    rng = np.random.default_rng(SEED)
    terrain = np.load(OUT / "laos_terrain_250m.npz")
    events = c.gfd_events()
    first = c.read_laos(events[0]["path"])
    transform, shape = first["transform"], first["shape"]
    adm1, adm2 = c.laos_units(1), c.laos_units(2)
    inside = c.mask_of([adm1.geometry.union_all()], transform, shape)
    district = np.zeros(shape, dtype="int16")
    for number, geometry in enumerate(adm2.geometry, 1):
        district[c.mask_of([geometry], transform, shape) & (district == 0)] = number
    # distance to a river in metres, from rasterised reaches (the pixel step is ~250 m)
    rivers = load_rivers_data(c.CACHE, include_medium=True).clip(c.LAOS_BOX)
    river_mask = c.mask_of(rivers.geometry, transform, shape) | _line_mask(rivers.geometry, transform, shape)
    step_m = abs(transform.a) * METRES_PER_DEGREE
    distance = distance_transform_edt(~river_mask) * step_m + step_m / 2

    layers = {
        name: terrain[name][: shape[0], : shape[1]] for name in ("hand_m", "elevation_m", "slope_deg", "upstream_km2")
    }
    usable = inside & (district > 0) & np.isfinite(layers["hand_m"]) & np.isfinite(layers["slope_deg"])
    np.savez_compressed(OUT / "pixels.npz", district=district, river_distance_m=distance, usable=usable, **layers)

    rows_event, rows_pixel, rows_y, kept, report = [], [], [], [], []
    for number, event in enumerate(events):
        cut = c.read_laos(event["path"])
        if cut is None or cut["shape"] != shape:
            continue
        flooded = cut["bands"]["flooded"]
        observed = (
            np.isfinite(flooded) & (cut["bands"]["clear_views"] > 0) & (cut["bands"]["jrc_perm_water"] != 1) & usable
        )
        positive = np.flatnonzero(observed & (flooded > 0))
        if len(positive) < MIN_PIXELS:
            continue
        negative = np.flatnonzero(observed & (flooded == 0))
        if len(positive) > CAP_POSITIVE:
            positive = rng.choice(positive, CAP_POSITIVE, replace=False)
        draw = min(CAP_NEGATIVE, NEGATIVES_PER_POSITIVE * len(positive), len(negative))
        negative = rng.choice(negative, draw, replace=False)
        index = len(kept)
        kept.append(event["dfo"])
        rows_event += [np.full(len(positive) + len(negative), index, dtype="int16")]
        rows_pixel += [np.concatenate([positive, negative]).astype("int64")]
        rows_y += [np.concatenate([np.ones(len(positive), "int8"), np.zeros(len(negative), "int8")])]
        report.append(
            f"{event['dfo']} {event['start']} flooded {len(positive)} not flooded drawn {len(negative)} of {int((observed & (flooded == 0)).sum())}"
        )
    np.savez_compressed(
        OUT / "pixel_events.npz",
        event=np.concatenate(rows_event),
        pixel=np.concatenate(rows_pixel),
        y=np.concatenate(rows_y),
        dfo=np.array(kept),
    )
    (c.RESULTS / "pixel_table.md").write_text(
        f"{len(kept)} events, {sum(len(x) for x in rows_y)} rows, {int(usable.sum())} usable Laos pixels\n"
        + "\n".join(report)
        + "\n"
    )
    print(open(c.RESULTS / "pixel_table.md").read())


def _line_mask(geometries, transform, shape) -> np.ndarray:
    """Pixels a line touches (all_touched), since lines rarely cover a pixel centre."""
    from rasterio.features import rasterize

    return rasterize(
        [(g, 1) for g in geometries], out_shape=shape, transform=transform, fill=0, dtype="uint8", all_touched=True
    ).astype(bool)


if __name__ == "__main__":
    main()
