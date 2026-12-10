"""
Transfer test of the Laos terrain model to Cambodia, Vietnam and Thailand (9 Dec 2026).

Question: do the Laos coefficients (``fine-flood-coefficients-2026-12-08.csv``, predictors standardised with Laos means and SDs)
rank pixels inside a district of another country better than chance, and how close do they come to a model refitted on that
country's own events? Same pixel table as Laos (``pixel_table.py``): every Global Flood Database footprint already downloaded
(chosen for overlapping Laos, so coverage of the other countries is partial) with at least MIN_PIXELS flooded pixels in the country;
flooded pixels versus observed-not-flooded pixels, excluding permanent water. Predictors: log(1 + HAND), log distance to a
HydroRIVERS reach, slope. HAND comes from ``hand_country.py`` (Cambodia 92 m, Thailand and Vietnam 185 m source cells).

Per split (30% of events held out, N_SPLITS random draws), on the held-out rows: within-district AUC of (a) the Laos coefficients,
(b) coefficients refitted in the country on the other events, (c) the same refit after shuffling HAND inside each district
(placebo; HAND-only model should fall to 0.5). Reuses ``model.py`` (fit, score_auc, subset, shuffled_hand).

Usage: ``pixi run python experiments/fine_flood/transfer_test.py KHM VNM THA``
Output: results/2026-12-08-fine-flood/transfer-<iso>.csv (per split) and transfer-summary.csv; memory is modest (rows are capped).
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import rasterio

from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import model as m
import pixel_table as pt

from climate_risk.data.gadm import load_units_in_country
from climate_risk.data_functions.rivers_data_loader import load_rivers_data

OUT = Path("data/processed/fine_flood")
N_SPLITS = 8
MIN_PIXELS = 10
CAP_POSITIVE, CAP_NEGATIVE, NEG_PER_POS = 100_000, 200_000, 10
FEATURES = {"full": ["hand", "river", "slope"], "hand_only": ["hand"], "river_only": ["river"]}
SEED = 20261209


def laos_reference():
    coef = pl.read_csv(c.RESULTS / "fine-flood-coefficients-2026-12-08.csv")
    beta = {
        name: np.array([coef.filter((pl.col("model") == name) & (pl.col("term") == t))["coef"][0] for t in terms])
        for name, terms in FEATURES.items()
    }
    stats = m.load()[3]
    return beta, stats


def build(iso: str, rng):
    z = np.load(OUT / f"{iso.lower()}_terrain_250m.npz")
    ox, oy = z["origin"]
    hand, slope = z["hand_m"], z["slope_deg"]
    shape = hand.shape
    transform = rasterio.Affine(c.STEP, 0, ox, 0, -c.STEP, oy)
    adm1, adm2 = load_units_in_country(iso, 1, c.CACHE), load_units_in_country(iso, 2, c.CACHE)
    inside = c.mask_of([adm1.geometry.union_all()], transform, shape)
    district = np.zeros(shape, dtype="int16")
    for number, geometry in enumerate(adm2.geometry, 1):
        district[c.mask_of([geometry], transform, shape) & (district == 0)] = number
    west, north = ox, oy
    box = (west, north - shape[0] * c.STEP, west + shape[1] * c.STEP, north)
    rivers = load_rivers_data(c.CACHE, include_medium=True).clip((box[0], box[1], box[2], box[3]))
    river_mask = c.mask_of(rivers.geometry, transform, shape) | pt._line_mask(rivers.geometry, transform, shape)
    step_m = c.STEP * pt.METRES_PER_DEGREE
    distance = distance_transform_edt(~river_mask) * step_m + step_m / 2
    usable = inside & (district > 0) & np.isfinite(hand) & np.isfinite(slope)
    ev, px, ys = [], [], []
    for event in c.gfd_events():
        with rasterio.open(event["path"]) as src:
            b = src.bounds
            if b.right <= box[0] or b.left >= box[2] or b.top <= box[1] or b.bottom >= box[3]:
                continue
            window = Window(int(round((ox - b.left) / c.STEP)), int(round((b.top - oy) / c.STEP)), shape[1], shape[0])
            data = src.read(window=window, boundless=True, fill_value=np.nan).astype("float32")
            bands = {name: data[i] for i, name in enumerate(src.descriptions)}
        flooded = bands["flooded"]
        observed = np.isfinite(flooded) & (bands["clear_views"] > 0) & (bands["jrc_perm_water"] != 1) & usable
        pos = np.flatnonzero(observed & (flooded > 0))
        if len(pos) < MIN_PIXELS:
            continue
        neg = np.flatnonzero(observed & (flooded == 0))
        if len(pos) > CAP_POSITIVE:
            pos = rng.choice(pos, CAP_POSITIVE, replace=False)
        neg = rng.choice(neg, min(CAP_NEGATIVE, NEG_PER_POS * len(pos), len(neg)), replace=False)
        index = len(ys)
        ev.append(np.full(len(pos) + len(neg), index, dtype="int16"))
        px.append(np.concatenate([pos, neg]).astype("int64"))
        ys.append(np.concatenate([np.ones(len(pos), "int8"), np.zeros(len(neg), "int8")]))
    raw = {
        "hand": np.log1p(np.clip(np.where(usable, hand, np.nan), 0, None)),
        "river": np.log(distance),
        "slope": slope.astype("float64"),
    }
    stats = {k: (np.nanmean(v[usable]), np.nanstd(v[usable])) for k, v in raw.items()}
    rows = dict(event=np.concatenate(ev).astype(int), pixel=np.concatenate(px), y=np.concatenate(ys).astype(int))
    rows["district"] = district.ravel()[rows["pixel"]].astype(int)
    return rows, raw, stats, district, usable, len(ys)


def main(isos: list[str]) -> None:
    beta_laos, stats_laos = laos_reference()
    summary = []
    for iso in isos:
        rng = np.random.default_rng(SEED)
        rows, raw, stats, district, usable, n_events = build(iso, rng)
        flooded = {d: int(((rows["district"] == d) & (rows["y"] == 1)).sum()) for d in np.unique(rows["district"])}
        keep = [d for d, n in flooded.items() if n >= m.MIN_DISTRICT_ROWS]
        rows["group"] = np.where(np.isin(rows["district"], keep), rows["district"], -1)
        groups = sorted(set(rows["group"]))
        print(
            iso,
            n_events,
            "events",
            len(rows["y"]),
            "rows",
            int(rows["y"].sum()),
            "flooded",
            len(groups),
            "groups",
            flush=True,
        )
        records = []
        for split in range(N_SPLITS):
            held = rng.random(n_events) < 0.3
            if held.sum() == 0 or held.all():
                held[rng.integers(n_events)] = True
            test_mask = held[rows["event"]]
            train = m.subset(rows, ~test_mask, m.FIT_ROWS, rng)
            test = m.subset(rows, test_mask, 300_000, rng)
            placebo = dict(raw, hand=m.shuffled_hand(raw["hand"], district, usable, rng))
            for name, names in FEATURES.items():
                transfer, _, n_d = m.score_auc(test, raw, stats_laos, names, beta_laos[name])
                b, _, ok = m.fit(train, raw, stats, names, groups, n_events)
                refit, _, _ = m.score_auc(test, raw, stats, names, b)
                row = dict(
                    iso=iso,
                    split=split,
                    model=name,
                    auc_laos_coefficients=transfer,
                    auc_refit_in_country=refit,
                    districts_scored=n_d,
                    converged=ok,
                )
                if name in ("full", "hand_only"):
                    bp, _, _ = m.fit(train, placebo, stats, names, groups, n_events)
                    row["auc_placebo_refit"] = m.score_auc(test, placebo, stats, names, bp)[0]
                records.append(row)
            print(
                iso,
                split,
                [
                    (r["model"], round(r["auc_laos_coefficients"], 3), round(r["auc_refit_in_country"], 3))
                    for r in records[-3:]
                ],
                flush=True,
            )
        df = pl.DataFrame(records, infer_schema_length=None)
        df.write_csv(c.RESULTS / f"transfer-{iso}.csv")
        s = (
            df.group_by("model")
            .agg(
                pl.col("auc_laos_coefficients").mean(),
                pl.col("auc_refit_in_country").mean(),
                pl.col("auc_placebo_refit").mean(),
                pl.col("districts_scored").mean(),
            )
            .with_columns(pl.lit(iso).alias("iso"), pl.lit(n_events).alias("events"))
        )
        summary.append(s)
        print(s, flush=True)
    pl.concat(summary).write_csv(c.RESULTS / "transfer-summary.csv")


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
