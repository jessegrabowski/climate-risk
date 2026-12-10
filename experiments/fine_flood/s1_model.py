"""
Sentinel-1 version of the within-district test (task 8 Dec c): does terrain explain where radar saw water inside a district?

Same model as ``model.py`` on the 90 m table from ``s1_pixel_table.py``: logit P(flooded) = day intercept + district intercept +
slopes x standardised predictors (log(1 + HAND), log distance to river, slope). Only observed cells are used (kind 0 and 1:
inside the swath, outside the product's exclusion mask and permanent water); excluded cells (kind 2) are not rows of the
model, they only feed the circularity check. Standard errors are clustered by district; 89% normal interval. Districts with
fewer than MIN_DISTRICT_ROWS flooded rows share one intercept.

Episodes: flood days less than EPISODE_GAP_DAYS apart form one episode (scenes of one flood are not independent). Holdouts:
30% of episodes, and 30% of 0.5 degree blocks. Within-district AUC as in ``model.py``. Placebo: log(1 + HAND) shuffled among the
cells of each district. Rule (e) compares HAND at 90 m with the 250 m HAND (the 250 m layer read at each cell's centre) in a
HAND-only model on the same rows; a 30 m HAND was not built.

Variants (flags): ``--strict`` positives need at least half of the observed 20 m pixels flooded (cells flooded less are
dropped); ``--no-stream`` leaves out cells draining at least 10 km2 (HAND exactly 0).
Usage: ``pixi run python -I experiments/fine_flood/s1_model.py [--strict] [--no-stream]``
Output: results/2026-12-08-fine-flood/s1-{coefficients,auc,circularity}-2026-12-08{suffix}.csv
"""

import sys
import warnings

from pathlib import Path

import numpy as np
import polars as pl
import statsmodels.api as sm

from sklearn.metrics import roc_auc_score

OUT = Path("data/processed/fine_flood")
RESULTS = Path("results/2026-12-08-fine-flood")
SEED = 20261208
N_SPLITS = 10
FIT_ROWS, MAIN_ROWS = 100_000, 250_000
MIN_DISTRICT_ROWS = 200
MIN_AUC_ROWS = 50
EPISODE_GAP_DAYS = 10
BLOCK_DEG = 0.5
Z89 = 1.598
COARSE, X0, Y0, GW = 3 / 3600, 99.8, 22.7, 9720
STEP250 = 0.002245788
ORIGIN250 = (100.0 - 0.204 * STEP250, 22.5 + 0.754 * STEP250)
STRICT, NO_STREAM = "--strict" in sys.argv, "--no-stream" in sys.argv
SUFFIX = ("-strict" if STRICT else "") + ("-no-stream" if NO_STREAM else "")
FEATURES = {
    "full": ["hand", "river", "slope"],
    "river_only": ["river"],
    "hand_only": ["hand"],
    "hand250_only": ["hand250"],
}


def load() -> tuple[pl.DataFrame, dict]:
    table = pl.read_parquet(OUT / "s1_pixel_table_90m.parquet")
    row, col = table["cell"].to_numpy() // GW, table["cell"].to_numpy() % GW
    lat, lon = Y0 - (row + 0.5) * COARSE, X0 + (col + 0.5) * COARSE
    terrain = np.load(OUT / "laos_terrain_250m.npz")["hand_m"]
    r250 = np.clip(np.floor((ORIGIN250[1] - lat) / STEP250).astype(int), 0, terrain.shape[0] - 1)
    c250 = np.clip(np.floor((lon - ORIGIN250[0]) / STEP250).astype(int), 0, terrain.shape[1] - 1)
    h250 = terrain[r250, c250]
    table = table.with_columns(
        pl.Series("lat", lat), pl.Series("lon", lon), pl.Series("hand250_m", h250.astype("float32"))
    )
    return table, {}


def episodes(days: np.ndarray) -> dict[int, int]:
    """Episode number of each flood day: consecutive days less than EPISODE_GAP_DAYS apart share one."""
    dates = np.array(sorted(days))
    as_date = np.array([np.datetime64(f"{str(d)[:4]}-{str(d)[4:6]}-{str(d)[6:]}") for d in dates])
    new = np.r_[True, np.diff(as_date).astype(int) >= EPISODE_GAP_DAYS]
    return dict(zip(dates.tolist(), (np.cumsum(new) - 1).tolist()))


def shuffled(values: np.ndarray, cell: np.ndarray, district: np.ndarray, rng) -> np.ndarray:
    """Shuffle one value per cell among the cells of its district (every row of a cell gets the cell's new value)."""
    cells, first, inverse = np.unique(cell, return_index=True, return_inverse=True)
    value, dist = values[first].copy(), district[first]
    for d in np.unique(dist):
        idx = np.flatnonzero(dist == d)
        value[idx] = value[rng.permutation(idx)]
    return value[inverse]


def both_classes(rows):
    keep = np.ones(len(rows["y"]), bool)
    for key in ("day", "group"):
        for value in np.unique(rows[key]):
            m = rows[key] == value
            if rows["y"][m].min() == rows["y"][m].max():
                keep &= ~m
    return {k: v[keep] for k, v in rows.items()}


def design(rows, feats, names, groups, days):
    x = np.column_stack([(feats[k][rows["idx"]] - feats[k + "_stats"][0]) / feats[k + "_stats"][1] for k in names])
    day = (rows["day"][:, None] == days[None, 1:]).astype("float32")
    district = (rows["group"][:, None] == np.array(groups[1:])[None, :]).astype("float32")
    return x, np.hstack([day, district, x.astype("float32")])


def fit(rows, feats, names, groups, days, *, cluster=False):
    rows = both_classes(rows)
    _, full = design(rows, feats, names, groups, days)
    k = len(names)
    present = full.sum(axis=0) > 0
    present[-k:] = True
    full = full[:, present].astype("float64")
    model = sm.Logit(rows["y"], np.column_stack([np.ones(len(full)), full]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cluster:
            res = model.fit(
                method="newton", maxiter=60, disp=0, cov_type="cluster", cov_kwds={"groups": rows["district"]}
            )
        else:
            res = model.fit(method="newton", maxiter=60, disp=0)
    return res.params[-k:], (res.bse[-k:] if cluster else None), bool(res.mle_retvals["converged"])


def score_auc(rows, feats, names, beta):
    x = np.column_stack([(feats[k][rows["idx"]] - feats[k + "_stats"][0]) / feats[k + "_stats"][1] for k in names])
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
    return (float(np.average(aucs, weights=weights)) if aucs else np.nan), pooled, len(aucs)


def subset(rows, mask, limit, rng):
    idx = np.flatnonzero(mask)
    if len(idx) > limit:
        idx = np.sort(rng.choice(idx, limit, replace=False))
    return {k: v[idx] for k, v in rows.items()}


def circularity(table: pl.DataFrame) -> pl.DataFrame:
    """HAND and slope of excluded cells against observed cells, district by district."""
    t = table.with_columns((pl.col("kind") == 2).alias("excluded"))
    return (
        t.group_by("district", "excluded")
        .agg(
            pl.len().alias("rows"),
            pl.col("hand").median().alias("hand_median"),
            pl.col("slope").median().alias("slope_median"),
        )
        .sort("district", "excluded")
    )


def main() -> None:
    rng = np.random.default_rng(SEED)
    table, _ = load()
    circularity(table).write_csv(RESULTS / f"s1-circularity-2026-12-08{SUFFIX}.csv")
    t = table.filter(pl.col("kind") < 2)
    if STRICT:
        t = t.filter((pl.col("kind") == 0) | (pl.col("fl") >= 0.5 * pl.col("obs")))
    if NO_STREAM:
        t = t.filter(pl.col("upa") < 10.0)
    t = t.filter(pl.col("hand250_m").is_finite())
    day_to_ep = episodes(t["day"].unique().to_numpy())
    feats = {
        "hand": np.log1p(np.clip(t["hand"].to_numpy().astype("float64"), 0, None)),
        "river": np.log(t["river_m"].to_numpy().astype("float64") + 45.0),
        "slope": t["slope"].to_numpy().astype("float64"),
        "hand250": np.log1p(np.clip(t["hand250_m"].to_numpy().astype("float64"), 0, None)),
    }
    for k in list(feats):
        feats[k + "_stats"] = (feats[k].mean(), feats[k].std())
    y = t["kind"].to_numpy().astype(int)
    day = t["day"].to_numpy().astype(int)
    district = t["district"].to_numpy().astype(int)
    cell = t["cell"].to_numpy()
    ordered = np.array(sorted(day_to_ep))
    episode = np.array([day_to_ep[d] for d in ordered])[np.searchsorted(ordered, day)]
    flooded_rows = {d: int(((district == d) & (y == 1)).sum()) for d in np.unique(district)}
    keep = [d for d, n in flooded_rows.items() if n >= MIN_DISTRICT_ROWS]
    group = np.where(np.isin(district, keep), district, -1)
    groups = sorted(set(group.tolist()))
    days = np.array(sorted(set(day.tolist())))
    rows = dict(idx=np.arange(len(y)), y=y, day=day, district=district, group=group, episode=episode)
    n_ep = int(episode.max()) + 1
    block = (
        np.floor((Y0 - t["lat"].to_numpy()) / BLOCK_DEG) * 1000 + np.floor((t["lon"].to_numpy() - X0) / BLOCK_DEG)
    ).astype(int)
    print(
        f"{len(days)} days, {n_ep} episodes, {len(y)} rows, {int(y.sum())} flooded, {len(groups)} district groups",
        flush=True,
    )

    coefficients = []
    main_rows = subset(rows, np.ones(len(y), bool), MAIN_ROWS, rng)
    for name, names in FEATURES.items():
        beta, se, ok = fit(main_rows, feats, names, groups, days, cluster=True)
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
    pl.DataFrame(coefficients).write_csv(RESULTS / f"s1-coefficients-2026-12-08{SUFFIX}.csv")

    auc = []
    for kind in ("episode", "block"):
        for split in range(N_SPLITS):
            if kind == "episode":
                held = rng.random(n_ep) < 0.3
                if held.sum() == 0 or held.all():
                    held[rng.integers(n_ep)] = True
                test_mask = held[episode]
            else:
                blocks = np.unique(block)
                held = blocks[rng.random(len(blocks)) < 0.3]
                test_mask = np.isin(block, held)
            train = subset(rows, ~test_mask, FIT_ROWS, rng)
            test = subset(rows, test_mask, 300_000, rng)
            placebo_hand = shuffled(feats["hand"], cell, district, rng)
            placebo = dict(feats, hand=placebo_hand)
            for name, names in FEATURES.items():
                for variant, f in (("real", feats), ("placebo", placebo)):
                    if variant == "placebo" and name not in ("full", "hand_only"):
                        continue
                    beta, _, ok = fit(train, f, names, groups, days)
                    within, pooled, n_d = score_auc(test, f, names, beta)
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
                [(a["model"], a["variant"], round(a["auc_within_district"], 3)) for a in auc[-6:]],
                flush=True,
            )
            pl.DataFrame(auc).write_csv(RESULTS / f"s1-auc-2026-12-08{SUFFIX}.csv")


if __name__ == "__main__":
    main()
