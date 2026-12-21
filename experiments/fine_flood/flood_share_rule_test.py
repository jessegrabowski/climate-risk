"""
Is the flood-share rule (own record pulled towards the regional average, weight 10 events) right for all countries? Plan and pass marks:
results/2026-12-21-global-rule-tests/plan.md. Usage: ``pixi run python -I experiments/fine_flood/flood_share_rule_test.py``
"""

from pathlib import Path

import numpy as np
import polars as pl

from climate_risk.data_functions.emdat_processing import load_emdat_events

RES = Path("results/2026-12-21-global-rule-tests")
SPLITS, DRAWS, MIN_EVENTS, SEED = 400, 4000, 6, 20261221
RULES = {
    "current (region total, K10)": ("region", "total", 10),
    "own record only": ("region", "total", 0),
    "average only (region total)": ("region", "total", np.inf),
    "region total, K5": ("region", "total", 5),
    "region total, K20": ("region", "total", 20),
    "region total, K40": ("region", "total", 40),
    "world total, K10": ("world", "total", 10),
    "region country average, K10": ("region", "country", 10),
    "world country average, K10": ("world", "country", 10),
}


def main() -> None:
    ev = (
        load_emdat_events(Path("data"))
        .filter(
            pl.col("Disaster Type").is_in(["Flood", "Storm", "Mass movement (wet)"])
            & pl.col("date").dt.year().is_between(1981, 2023)
            & (pl.col("Total_Damage_Adjusted") > 0)
        )
        .select("ISO", "Subregion", pl.col("date").dt.year().alias("year"), (pl.col("Disaster Type") == "Flood").alias("flood"), pl.col("Total_Damage_Adjusted").alias("damage"))
    )  # fmt: skip
    isos, country = np.unique(ev["ISO"].to_numpy(), return_inverse=True)
    region_of = dict(zip(ev["ISO"], ev["Subregion"], strict=True))
    region = np.unique([region_of[i] for i in isos], return_inverse=True)[1]
    damage, flood, year = ev["damage"].to_numpy().astype(float), ev["flood"].to_numpy(), ev["year"].to_numpy()
    nc = len(isos)

    def totals(mask):
        return (
            np.bincount(country[mask], minlength=nc),
            np.bincount(country[mask], damage[mask] * flood[mask], nc),
            np.bincount(country[mask], damage[mask], nc),
        )

    def target(n, f, h, scope, kind, without_self=False):
        group = region if scope == "region" else np.zeros(nc, int)
        if kind == "country":
            w = n / (n + 10)
            top, bottom = w * f / np.maximum(h, 1e-9), w
        else:
            top, bottom = f, h
        t, b = np.bincount(group, top)[group], np.bincount(group, bottom)[group]
        if without_self:
            t, b = t - top, b - bottom
        world = top.sum() / bottom.sum()
        return np.where(b > 1e-6, t / np.maximum(b, 1e-6), world)

    def estimate(n, f, h, rule):
        scope, kind, k = rule
        t = target(n, f, h, scope, kind)
        raw = np.where(h > 0, f / np.maximum(h, 1e-9), t)
        return t if np.isinf(k) else np.where(n + k > 0, (n * raw + k * t) / np.maximum(n + k, 1e-9), t)

    n_all, f_all, h_all = totals(np.ones(len(damage), bool))
    scored = n_all >= MIN_EVENTS
    rng = np.random.default_rng(SEED)

    def errors(train):
        n, f, h = totals(train)
        _, ft, ht = totals(~train)
        truth = np.where(ht > 0, ft / np.maximum(ht, 1e-9), np.nan)
        out = {name: (estimate(n, f, h, rule) - truth) ** 2 for name, rule in RULES.items()}
        for scope in ("region", "world"):
            for kind in ("total", "country"):
                out[f"no own record: {scope} {kind}"] = (target(n, f, h, scope, kind, True) - truth) ** 2
        return out

    total = None
    for _ in range(SPLITS):
        order = np.lexsort((rng.random(len(damage)), country))
        rank = np.arange(len(damage)) - np.searchsorted(country[order], country[order])
        train = np.zeros(len(damage), bool)
        train[order] = (rank + rng.integers(0, 2, nc)[country[order]]) % 2 == 0
        e = errors(train)
        total = {k: v + (0 if total is None else total[k]) for k, v in e.items()}
    random_half = {k: v[scored] / SPLITS for k, v in total.items()}
    early = year <= 2004
    enough = scored & (np.bincount(country[early], minlength=nc) >= 1) & (np.bincount(country[~early], minlength=nc) >= 3)  # fmt: skip
    by_time = {k: v[enough] for k, v in errors(early).items()}

    rows = []
    n_scored = n_all[scored]
    for check, res in (("random halves", random_half), ("1981-2004 to 2005-2023", by_time)):
        m = len(res["own record only"])
        pick = rng.integers(0, m, (DRAWS, m))
        for name, v in res.items():
            ref = res["no own record: region total" if name.startswith("no own") else "current (region total, K10)"]
            diff = v - ref
            lo, hi = np.quantile(diff[pick].mean(1), [0.055, 0.945])
            row = {"check": check, "rule": name, "countries": m, "mse": v.mean(), "rmse": np.sqrt(v.mean()), "diff": diff.mean(), "lo": lo, "hi": hi}  # fmt: skip
            if check == "random halves":
                row |= {"rmse_6_20": np.sqrt(v[n_scored <= 20].mean()), "rmse_over_20": np.sqrt(v[n_scored > 20].mean())}  # fmt: skip
            rows.append(row)
    table = pl.DataFrame(rows, infer_schema_length=None)
    table.write_csv(RES / "flood_share.csv")
    with pl.Config(tbl_rows=40, tbl_cols=20, float_precision=4, fmt_str_lengths=40, tbl_width_chars=200):
        print(table)
    now = {name: estimate(n_all, f_all, h_all, RULES[name]) for name in RULES}
    per = pl.DataFrame({"iso": isos, "region": [region_of[i] for i in isos], "priced": n_all, "raw": f_all / h_all} | now)  # fmt: skip
    per.write_csv(RES / "flood_share_by_country.csv")
    with pl.Config(tbl_rows=40, tbl_cols=20, float_precision=2, tbl_width_chars=220):
        print(per.filter(pl.col("iso").is_in(["LAO", "KHM", "MMR", "THA", "VNM", "PHL", "IDN", "IND", "PAK", "TCD", "BFA", "BDI", "MAR"])))  # fmt: skip


if __name__ == "__main__":
    main()
