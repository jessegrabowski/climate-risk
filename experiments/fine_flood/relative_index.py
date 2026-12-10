"""
Relative flood index on the 250 m grid over Laos (follow-up to the fine-flood test; scope note 2026-12-08d).

Refits the within-district model of ``model.py`` with log(1 + HAND) and log river distance only (slope dropped: its sign was
unstable between the MODIS and radar fits), then turns the slopes into a weight per pixel, w = exp(b_hand z_hand + b_river
z_river), where z are the same standardised predictors as in the fit. The weights are divided by their mean over the usable
pixels of each ADM2 district, so every district averages 1; the index says where inside a district a flood is more likely, not
how likely it is (the fitted intercepts are not probabilities, see the scope note). Indices above CAP are set to CAP.
Held-out within-district AUC of this two-predictor model is computed with the same event and block holdouts as ``model.py``.

Usage: ``pixi run python -I experiments/fine_flood/relative_index.py``
Output: data/processed/fine_flood/laos_relative_flood_index_250m.npz (gitignored; derived from Copernicus DEM and HydroRIVERS),
results/2026-12-08-fine-flood/{relative-index-coefficients,relative-index-auc,relative-index-districts}-2026-12-08.csv and
relative-index-map-2026-12-08.png
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as m

CAP = 20.0
NAMES = ["hand", "river"]
OUTFILE = m.OUT / "laos_relative_flood_index_250m.npz"


def main() -> None:
    rng = np.random.default_rng(m.SEED)
    px, tab, raw, stats = m.load()
    district_grid, usable = px["district"], px["usable"]
    rows = dict(event=tab["event"].astype(int), pixel=tab["pixel"], y=tab["y"].astype(int))
    rows["district"] = district_grid.ravel()[rows["pixel"]].astype(int)
    n_events = int(rows["event"].max()) + 1
    flooded = {d: int(((rows["district"] == d) & (rows["y"] == 1)).sum()) for d in np.unique(rows["district"])}
    keep = [d for d, n in flooded.items() if n >= m.MIN_DISTRICT_ROWS]
    rows["group"] = np.where(np.isin(rows["district"], keep), rows["district"], -1)
    groups = sorted(set(rows["group"]))
    print(
        f"{n_events} events, {len(rows['y'])} rows, {int(rows['y'].sum())} flooded, {len(groups)} district groups",
        flush=True,
    )

    main_rows = m.subset(rows, np.ones(len(rows["y"]), bool), m.MAIN_ROWS, rng)
    beta, se, ok = m.fit(main_rows, raw, stats, NAMES, groups, n_events, cluster=True)
    coefficients = [
        dict(term=k, coef=float(b), se=float(s), lo89=float(b - m.Z89 * s), hi89=float(b + m.Z89 * s), converged=ok)
        for k, b, s in zip(NAMES, beta, se)
    ]
    pl.DataFrame(coefficients).write_csv(m.c.RESULTS / "relative-index-coefficients-2026-12-08.csv")
    print(coefficients, flush=True)

    # the index
    z = [(raw[k] - stats[k][0]) / stats[k][1] for k in NAMES]
    score = beta[0] * z[0] + beta[1] * z[1]
    weight = np.where(usable, np.exp(np.where(usable, score, 0.0)), np.nan)
    index = np.full(weight.shape, np.nan, dtype="float32")
    table = []
    for d in np.unique(district_grid[usable]):
        sel = usable & (district_grid == d)
        mean = np.nanmean(weight[sel])
        w = np.minimum(weight[sel] / mean, CAP)
        index[sel] = w
        table.append(
            dict(
                district=int(d),
                pixels=int(sel.sum()),
                p01=float(np.quantile(w, 0.01)),
                median=float(np.median(w)),
                p99=float(np.quantile(w, 0.99)),
                share_above_2=float((w > 2).mean()),
                share_below_half=float((w < 0.5).mean()),
                share_capped=float((w >= CAP).mean()),
            )
        )
    pl.DataFrame(table).write_csv(m.c.RESULTS / "relative-index-districts-2026-12-08.csv")
    np.savez_compressed(
        OUTFILE,
        index=index,
        origin=np.array(m.c.ORIGIN),
        step=m.c.STEP,
        cap=CAP,
        coef=beta,
        terms=np.array(NAMES),
        note="relative index, mean 1 per ADM2 district; not a probability",
    )
    print(
        "index range",
        float(np.nanmin(index)),
        float(np.nanmax(index)),
        "district medians (min, max)",
        min(t["median"] for t in table),
        max(t["median"] for t in table),
        flush=True,
    )

    # held-out skill of the two-predictor model
    ny, nx = district_grid.shape
    yy, xx = np.indices((ny, nx))
    block = (np.floor((yy * m.c.STEP) / m.BLOCK_DEG) * 1000 + np.floor((xx * m.c.STEP) / m.BLOCK_DEG)).astype(int)
    row_block = block.ravel()[rows["pixel"]]
    auc = []
    for kind in ("event", "block"):
        for split in range(m.N_SPLITS):
            if kind == "event":
                held = rng.random(n_events) < 0.3
                if held.sum() == 0 or held.all():
                    held[rng.integers(n_events)] = True
                test_mask = held[rows["event"]]
            else:
                blocks = np.unique(row_block)
                held = set(blocks[rng.random(len(blocks)) < 0.3])
                test_mask = np.isin(row_block, list(held))
            train = m.subset(rows, ~test_mask, m.FIT_ROWS, rng)
            test = m.subset(rows, test_mask, 400_000, rng)
            b, _, conv = m.fit(train, raw, stats, NAMES, groups, n_events)
            within, pooled, n_d = m.score_auc(test, raw, stats, NAMES, b)
            auc.append(
                dict(
                    holdout=kind,
                    split=split,
                    auc_within_district=within,
                    auc_pooled=pooled,
                    districts_scored=n_d,
                    converged=conv,
                )
            )
        print(kind, [round(a["auc_within_district"], 3) for a in auc if a["holdout"] == kind], flush=True)
    pl.DataFrame(auc).write_csv(m.c.RESULTS / "relative-index-auc-2026-12-08.csv")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 9))
    shown = np.log2(np.clip(index, 0.05, CAP))
    img = ax.imshow(
        shown,
        cmap="RdYlBu_r",
        vmin=-3,
        vmax=3,
        extent=(m.c.ORIGIN[0], m.c.ORIGIN[0] + nx * m.c.STEP, m.c.ORIGIN[1] - ny * m.c.STEP, m.c.ORIGIN[1]),
    )
    cb = fig.colorbar(img, ax=ax, shrink=0.6, ticks=[-3, -2, -1, 0, 1, 2, 3])
    cb.ax.set_yticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"])
    cb.set_label("relative flood index (district average = 1)")
    ax.set_xlim(100, 107.7)
    ax.set_ylim(13.9, 22.5)
    ax.set_title(
        "Laos: where inside a district floods are more likely\n(HAND and river distance, 250 m; an index, not a probability)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(m.c.RESULTS / "relative-index-map-2026-12-08.png", dpi=130)


if __name__ == "__main__":
    main()
