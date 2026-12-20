"""Part 1, amendment 1: scores on the 5-fold split by event (fixed seed, same folds as district_field_k3.py --fold), reported, not decisive.
Each flood event 2000-2018 naming districts is scored by the K3 / K1 fit that left its fold out. TECH and GEO are single fits on 2000-2018 of non-flood events (no flood leakage).
Score = log(key mass in named districts / key mass in country); gain vs K0 (population 2005) with standard error from events.
Usage: pixi run python -I experiments/spatial_hazard/district_field_eval_folds.py. Output: results/2026-12-10-gp-district-field/part1_folds_gain.csv"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments/spatial_hazard")
import district_field_k3 as k3
import district_field_eval as ev
import space_time as st

RES, ISOS = k3.RESULTS, ev.ISOS


def main() -> None:
    geo = st.build_geography(ISOS)
    saved = pd.read_parquet(k3.FOOT / "sea_atoms_pop.parquet")
    iso_arr = saved["iso"].to_numpy()
    k0 = saved["pop2005"].to_numpy().astype(float)
    full = k3.build_record(geo, k3.EVENT_SET["K3"], 2000, 2018)
    all_ids = sorted({d for ids in full["ids"] for d in ids})
    order = np.random.default_rng(k3.SEED).permutation(len(all_ids))
    fold_of = {all_ids[i]: j % 5 for j, i in enumerate(order)}
    rows = {f: [] for f in range(5)}
    for (lvl, _, _), union, ids in zip(full["keys"], full["unions"], full["ids"]):
        if lvl == "ADM0":
            continue
        for f in range(5):
            n = sum(fold_of[d] == f for d in ids)
            if n:
                rows[f].append((iso_arr[np.asarray(union)[0]], np.asarray(union), n))
    placebo = {lab: ev.read(run)["share_mean"].to_numpy() for run, lab in (("TECH_2000-2018", "K3-tech"), ("GEO_2000-2018", "K3-geo"), ("DRY_2000-2018", "K3-dry"))}
    out = []
    for f in range(5):
        keys = {"K3": ev.read(f"K3_fold{f}_2000-2018")["share_mean"].to_numpy(), **placebo}
        d1 = ev.read(f"K1_fold{f}_2000-2018")
        keys["K1"] = k0 * np.exp(float(d1["river_slope_mean"].iloc[0]) * saved["river_z"].to_numpy())
        for lab, w in keys.items():
            for scope in ("ALL", *ISOS):
                r = [x for x in rows[f] if scope == "ALL" or x[0] == scope]
                if r:
                    s_k, s_0 = ev.score_rows(r, iso_arr, w), ev.score_rows(r, iso_arr, k0)
                    out.append(pd.DataFrame(dict(key=lab, scope=scope, fold=f, d=s_k - s_0, k0=s_0)))
    d = pd.concat(out)
    d = d[np.isfinite(d.d)]
    res = []
    for (key, scope), g in d.groupby(["key", "scope"]):
        res.append(dict(key=key, scope=scope, events=len(g), k0_score=g.k0.mean(), gain=g.d.mean(), se=g.d.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan))
    res = pd.DataFrame(res)
    res["ratio"] = res.gain / res.se
    res.to_csv(RES / "part1_folds_gain.csv", index=False)
    pf = d[d.scope == "ALL"].groupby(["key", "fold"]).d.mean().unstack().round(3)
    print(res.round(3).to_string(index=False))
    print("per-fold pooled gain\n", pf)


if __name__ == "__main__":
    main()
