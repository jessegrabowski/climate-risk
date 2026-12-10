"""
Link test (task 8 Dec e), step 3: checks on ``link_model.py``: (a) the flooded-population coefficient with each country dropped,
(b) held-out AUC for the date-shifted placebo outcomes, (c) the effect split into a region norm (the region's mean log flooded
population over its other satellite events) and the event-specific deviation from it.
Usage: ``pixi run python -I experiments/fine_flood/link_checks.py``  Output: results/2026-12-08-fine-flood/link-checks-2026-12-08.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import link_model as lm


def main() -> None:
    rng = np.random.default_rng(lm.SEED)
    t = (
        pl.read_parquet(lm.OUT / "link_region_events.parquet")
        .with_columns(
            (pl.col("observed_km2") / pl.col("region_area_km2")).alias("coverage"),
            pl.col("flooded_pop").add(1).log().alias("lflood_pop"),
            pl.col("region_pop").add(1).log().alias("lpop"),
        )
        .filter(pl.col("coverage") >= lm.MIN_COVER)
    )
    n_region = t.group_by("gid").agg(pl.len().alias("n"), pl.col("lflood_pop").sum().alias("s"))
    t = (
        t.join(n_region, on="gid")
        .with_columns(
            ((pl.col("s") - pl.col("lflood_pop")) / (pl.col("n") - 1).clip(lower_bound=1)).alias("lregion_norm")
        )
        .filter(pl.col("n") > 1)
    )
    t = t.with_columns((pl.col("lflood_pop") - pl.col("lregion_norm")).alias("ldev"))
    floods, _ = lm.emdat_floods()
    outcomes = {
        "recorded": lm.label(t, floods)[0],
        "placebo_minus1y": lm.label(t, floods, -365)[0],
        "placebo_plus1y": lm.label(t, floods, 365)[0],
    }
    cluster = t["dfo"].to_numpy()
    rows = []
    # (a) drop one country
    y = outcomes["recorded"]
    for drop in [None] + lm.ISOS:
        keep = (t["iso"] != drop).to_numpy() if drop else np.ones(t.height, bool)
        sub = t.filter(pl.Series(keep))
        r = lm.fit(sub, y[keep], ["lflood_pop", "lpop"], True, cluster[keep])
        # drop the country dummy of an absent country and keep the identifiable ones: refit with present countries only
        rows.append(
            dict(
                check="drop_country",
                detail=drop or "none",
                term="lflood_pop",
                coef=float(r.params[1]),
                lo89=float(r.params[1] - lm.Z89 * r.bse[1]),
                hi89=float(r.params[1] + lm.Z89 * r.bse[1]),
            )
        )
    # (b) placebo held-out AUC and (c) region norm versus event deviation
    events = np.unique(cluster)
    for name, yy in outcomes.items():
        gains = []
        for _ in range(lm.N_SPLITS):
            test = np.isin(cluster, events[rng.random(len(events)) < 0.3])
            if yy[test].sum() == 0 or yy[~test].sum() == 0:
                continue
            a = []
            for names in (["lpop"], ["lflood_pop", "lpop"]):
                r = lm.fit(t.filter(pl.Series(~test)), yy[~test], names, True)
                a.append(roc_auc_score(yy[test], lm.design(t.filter(pl.Series(test)), names, True) @ r.params))
            gains.append(a)
        g = np.array(gains)
        rows.append(
            dict(
                check="heldout_auc",
                detail=name,
                term="baseline / with flooded population",
                coef=float(g[:, 0].mean()),
                lo89=float(g[:, 1].mean()),
                hi89=float(np.mean(g[:, 1] - g[:, 0])),
            )
        )
        r = lm.fit(t, yy, ["lregion_norm", "ldev", "lpop"], True, cluster)
        for i, term in ((1, "region_norm"), (2, "event_deviation")):
            rows.append(
                dict(
                    check="norm_vs_deviation",
                    detail=name,
                    term=term,
                    coef=float(r.params[i]),
                    lo89=float(r.params[i] - lm.Z89 * r.bse[i]),
                    hi89=float(r.params[i] + lm.Z89 * r.bse[i]),
                )
            )
    out = pl.DataFrame(rows)
    out.write_csv(c.RESULTS / "link-checks-2026-12-08.csv")
    pl.Config.set_tbl_rows(40)
    print(out.with_columns(pl.col("coef", "lo89", "hi89").round(3)))


if __name__ == "__main__":
    main()
