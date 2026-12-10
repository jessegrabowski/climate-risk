"""
Steps C to E of the fine-flood test (task 8 Dec b): does terrain explain WHERE water went inside a district?

Model: logit P(pixel flooded in event) = event intercept + district intercept + slopes x standardised predictors, with
the predictors log(1 + HAND), log distance to the nearest HydroRIVERS reach and slope. Because every pixel's district
intercept is in the model, only the contrast between pixels of one district identifies the slopes. Standard errors are
clustered by district (neighbouring pixels are strongly correlated, so plain standard errors would be far too small); the
interval shown is the 89% normal interval. Districts with fewer than MIN_DISTRICT_ROWS flooded rows share one intercept.

Held-out score: the linear predictor from the predictors only (a district intercept is a constant inside a district, so it
cannot change a within-district ranking). The within-district AUC is the area under the ROC curve computed district by
district over held-out rows, averaged with weights equal to each district's flooded rows; districts need at least
MIN_AUC_ROWS rows of each class. Two holdouts, N_SPLITS random draws each: 30% of EVENTS held out (the rule's holdout),
and 30% of 0.5 degree spatial BLOCKS held out (all events in those blocks). The placebo shuffles log(1 + HAND) among the
pixels of each district (a fresh shuffle per split) and refits, for the HAND-only model (the clean test, which should fall
to 0.5) and for the full model (which keeps real river distance and slope, so it only shows how much HAND adds).

Rows are thinned uniformly to FIT_ROWS for the split fits and MAIN_ROWS for the full fit (thinning keeps each event's
flooded share).

Usage: ``pixi run python experiments/fine_flood/model.py [--drop-persistent]``. The flag leaves out pixels flooded in at least half of
the events that observed them (at least 4), a robustness check for wetlands and water the permanent-water layer misses; its files
get the suffix ``-persistent-dropped``. ``flood_frequency.npz`` comes from the one-off count in the session (see summary).
Output: results/2026-12-08-fine-flood/{fine-flood-coefficients,fine-flood-auc}-2026-12-08.csv
"""

import sys
import warnings

from pathlib import Path

import numpy as np
import polars as pl
import statsmodels.api as sm

from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

OUT = Path("data/processed/fine_flood")
SEED = 20261208
N_SPLITS = 20
FIT_ROWS, MAIN_ROWS = 150_000, 500_000
MIN_DISTRICT_ROWS = 200
MIN_AUC_ROWS = 50
BLOCK_DEG = 0.5
Z89 = 1.598  # normal quantile for a central 89% interval
PERSISTENT = "--drop-persistent" in sys.argv
SUFFIX = "-persistent-dropped" if PERSISTENT else ""
FEATURES = {"full": ["hand", "river", "slope"], "river_only": ["river"], "hand_only": ["hand"]}


def load():
    px = np.load(OUT / "pixels.npz")
    tab = np.load(OUT / "pixel_events.npz")
    usable = px["usable"]
    raw = {
        "hand": np.log1p(
            np.clip(np.where(usable, px["hand_m"], np.nan), 0, None)
        ),  # negative HAND (DEM pits) counts as 0
        "river": np.log(px["river_distance_m"]),
        "slope": px["slope_deg"].astype("float64"),
    }
    stats = {k: (np.nanmean(v[usable]), np.nanstd(v[usable])) for k, v in raw.items()}
    return px, tab, raw, stats


def shuffled_hand(hand, district, usable, rng):
    out = hand.copy()
    for d in np.unique(district[usable]):
        idx = np.flatnonzero((district == d) & usable)
        out.flat[idx] = hand.flat[rng.permutation(idx)]
    return out


def design(rows, grid, stats, names, groups, n_events):
    pix = rows["pixel"]
    x = np.column_stack([(grid[k].ravel()[pix] - stats[k][0]) / stats[k][1] for k in names])
    event = np.eye(n_events)[rows["event"]]
    district = (
        np.column_stack([(rows["group"] == g).astype(float) for g in groups[1:]])
        if len(groups) > 1
        else np.empty((len(pix), 0))
    )
    return x, np.hstack([event, district, x])


def both_classes(rows):
    """Rows whose event and district group each hold flooded and not-flooded rows; the others only feed a diverging intercept."""
    keep = np.ones(len(rows["y"]), bool)
    for key in ("event", "group"):
        for value in np.unique(rows[key]):
            m = rows[key] == value
            if rows["y"][m].min() == rows["y"][m].max():
                keep &= ~m
    return {k: v[keep] for k, v in rows.items()}


def fit(rows, grid, stats, names, groups, n_events, *, cluster=False):
    rows = both_classes(rows)
    x, full = design(rows, grid, stats, names, groups, n_events)
    k = len(names)
    present = full.sum(axis=0) > 0  # an intercept with no rows in a thinned sample would make the fit singular
    present[-k:] = True
    full = full[:, present]
    model = sm.Logit(rows["y"], full)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cluster:
            result = model.fit(
                method="newton", maxiter=60, disp=0, cov_type="cluster", cov_kwds={"groups": rows["district"]}
            )
        else:
            result = model.fit(method="newton", maxiter=60, disp=0)
    return result.params[-k:], (result.bse[-k:] if cluster else None), bool(result.mle_retvals["converged"])


def score_auc(rows, grid, stats, names, beta):
    x = np.column_stack([(grid[k].ravel()[rows["pixel"]] - stats[k][0]) / stats[k][1] for k in names])
    s = x @ beta
    y, d = rows["y"], rows["district"]
    pooled = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan
    aucs, weights = [], []
    for district in np.unique(d):
        m = d == district
        pos = int(y[m].sum())
        if pos >= MIN_AUC_ROWS and (m.sum() - pos) >= MIN_AUC_ROWS:
            aucs.append(roc_auc_score(y[m], s[m]))
            weights.append(pos)
    within = float(np.average(aucs, weights=weights)) if aucs else np.nan
    return within, pooled, len(aucs)


def subset(rows, mask, limit, rng):
    idx = np.flatnonzero(mask)
    if len(idx) > limit:
        idx = np.sort(rng.choice(idx, limit, replace=False))
    return {k: v[idx] for k, v in rows.items()}


def main() -> None:
    rng = np.random.default_rng(SEED)
    px, tab, raw, stats = load()
    district_grid = px["district"]
    usable = px["usable"]
    rows = dict(event=tab["event"].astype(int), pixel=tab["pixel"], y=tab["y"].astype(int))
    rows["district"] = district_grid.ravel()[rows["pixel"]].astype(int)
    if PERSISTENT:  # robustness: leave out pixels flagged flooded in at least half the events that observed them
        frequency = np.load(OUT / "flood_frequency.npz")
        share = frequency["flooded"] / np.maximum(frequency["observed"], 1)
        persistent = ((frequency["observed"] >= 4) & (share >= 0.5)).ravel()[rows["pixel"]]
        print(f"dropping {int(persistent.sum())} rows from persistently flooded pixels", flush=True)
        rows = {k: v[~persistent] for k, v in rows.items()}
    n_events = int(rows["event"].max()) + 1
    flooded_rows = {d: int(((rows["district"] == d) & (rows["y"] == 1)).sum()) for d in np.unique(rows["district"])}
    keep = [d for d, n in flooded_rows.items() if n >= MIN_DISTRICT_ROWS]
    rows["group"] = np.where(np.isin(rows["district"], keep), rows["district"], -1)
    groups = sorted(set(rows["group"]))
    print(
        f"{n_events} events, {len(rows['y'])} rows, {int(rows['y'].sum())} flooded, {len(groups)} district groups",
        flush=True,
    )

    # block id of each pixel for the spatial holdout
    ny, nx = district_grid.shape
    yy, xx = np.indices((ny, nx))
    step = 0.002245788
    block = (np.floor((yy * step) / BLOCK_DEG) * 1000 + np.floor((xx * step) / BLOCK_DEG)).astype(int)
    row_block = block.ravel()[rows["pixel"]]

    # C: full-sample fits with district-clustered errors
    coefficients = []
    main_rows = subset(rows, np.ones(len(rows["y"]), bool), MAIN_ROWS, rng)
    for name, names in FEATURES.items():
        beta, se, ok = fit(main_rows, raw, stats, names, groups, n_events, cluster=True)
        for k, b, s in zip(names, beta, se):
            coefficients.append(
                dict(
                    model=name,
                    term=k,
                    coef=float(b),
                    se=float(s),
                    lo89=float(b - Z89 * s),
                    hi89=float(b + Z89 * s),
                    converged=ok,
                    rows=len(main_rows["y"]),
                )
            )
        print(name, [(k, round(float(b), 3), round(float(s), 3)) for k, b, s in zip(names, beta, se)], ok, flush=True)
    pl.DataFrame(coefficients).write_csv(c.RESULTS / f"fine-flood-coefficients-2026-12-08{SUFFIX}.csv")

    # D and E: holdouts and the placebo
    auc = []
    for kind in ("event", "block"):
        for split in range(N_SPLITS):
            if kind == "event":
                held = rng.random(n_events) < 0.3
                if held.sum() == 0 or held.all():
                    held[rng.integers(n_events)] = True
                test_mask = held[rows["event"]]
            else:
                blocks = np.unique(row_block)
                held = set(blocks[rng.random(len(blocks)) < 0.3])
                test_mask = np.isin(row_block, list(held))
            train = subset(rows, ~test_mask, FIT_ROWS, rng)
            test = subset(rows, test_mask, 400_000, rng)
            placebo = dict(raw, hand=shuffled_hand(raw["hand"], district_grid, usable, rng))
            for name, names in FEATURES.items():
                for variant, grid in (("real", raw), ("placebo", placebo)):
                    if variant == "placebo" and name not in ("full", "hand_only"):
                        continue
                    beta, _, ok = fit(train, grid, stats, names, groups, n_events)
                    within, pooled, n_d = score_auc(test, grid, stats, names, beta)
                    auc.append(
                        dict(
                            holdout=kind,
                            split=split,
                            model=name,
                            variant=variant,
                            auc_within_district=within,
                            auc_pooled=pooled,
                            districts_scored=n_d,
                            converged=ok,
                            test_rows=len(test["y"]),
                        )
                    )
            print(
                kind,
                split,
                [(a["model"], a["variant"], round(a["auc_within_district"], 3)) for a in auc[-5:]],
                flush=True,
            )
    pl.DataFrame(auc).write_csv(c.RESULTS / f"fine-flood-auc-2026-12-08{SUFFIX}.csv")


if __name__ == "__main__":
    main()
