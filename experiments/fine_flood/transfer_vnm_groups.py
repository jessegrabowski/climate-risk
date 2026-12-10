"""
Vietnam transfer test per group (log item 21, open part): Laos coefficients, terrain (HAND) only, river only, refit in the group and the
HAND-shuffled placebo, within-district AUC on held-out events (5 splits), for the upland and the delta/coastal districts defined in
``vnm_district_class.parquet`` (``n`` = district number in the ADM2 order used by ``transfer_test.build``).
Usage: ``systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 pixi run python experiments/fine_flood/transfer_vnm_groups.py``
Output: results/2026-12-08-fine-flood/transfer-VNM-groups.csv
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import model as m
import transfer_test as t

N_SPLITS = 5


def main() -> None:
    beta, stats_laos = t.laos_reference()
    rng = np.random.default_rng(t.SEED)
    rows, raw, stats, district, usable, n_events = t.build("VNM", rng)
    delta_numbers = (
        pl.read_parquet(t.OUT / "vnm_district_class.parquet").filter(pl.col("delta_coastal"))["n"].to_numpy()
    )
    in_delta = np.isin(rows["district"], delta_numbers)
    records = []
    for group, mask in (("upland", ~in_delta), ("delta/coastal", in_delta)):
        sub = {k: v[mask] for k, v in rows.items()}
        flooded = {d: int(((sub["district"] == d) & (sub["y"] == 1)).sum()) for d in np.unique(sub["district"])}
        keep = [d for d, n in flooded.items() if n >= m.MIN_DISTRICT_ROWS]
        sub["group"] = np.where(np.isin(sub["district"], keep), sub["district"], -1)
        groups = sorted(set(sub["group"]))
        print(group, len(sub["y"]), "rows", int(sub["y"].sum()), "flooded", len(groups), "groups", flush=True)
        for split in range(N_SPLITS):
            held = rng.random(n_events) < 0.3
            if held.sum() == 0 or held.all():
                held[rng.integers(n_events)] = True
            test_mask = held[sub["event"]]
            train, test = m.subset(sub, ~test_mask, m.FIT_ROWS, rng), m.subset(sub, test_mask, 300_000, rng)
            placebo = dict(raw, hand=m.shuffled_hand(raw["hand"], district, usable, rng))
            for name, names in t.FEATURES.items():
                laos, _, n_d = m.score_auc(test, raw, stats_laos, names, beta[name])
                b, _, ok = m.fit(train, raw, stats, names, groups, n_events)
                row = dict(
                    group=group,
                    split=split,
                    model=name,
                    auc_laos_coefficients=laos,
                    auc_refit_in_group=m.score_auc(test, raw, stats, names, b)[0],
                    districts_scored=n_d,
                )
                if name in ("full", "hand_only"):
                    bp, _, _ = m.fit(train, placebo, stats, names, groups, n_events)
                    row["auc_placebo_refit"] = m.score_auc(test, placebo, stats, names, bp)[0]
                records.append(row)
            print(group, split, [(r["model"], round(r["auc_laos_coefficients"], 3)) for r in records[-3:]], flush=True)
    df = pl.DataFrame(records, infer_schema_length=None)
    df.write_csv(c.RESULTS / "transfer-VNM-groups.csv")
    print(
        df.group_by("group", "model")
        .agg(
            pl.col("auc_laos_coefficients").mean(),
            pl.col("auc_refit_in_group").mean(),
            pl.col("auc_placebo_refit").mean(),
            pl.col("districts_scored").mean(),
        )
        .sort("group", "model"),
        flush=True,
    )


if __name__ == "__main__":
    main()
