"""
Investigation of the landlocked shift: exact split of the change in each damage-side linear predictor (size location,
chance of a priced loss) between the main spec and the spec with term a, for one country at 2023 conditions (observed
weather years, controls fixed at 2023, as the dial). Posterior means. Counts are not part of loss version b.
Usage: ``part6_split.py <ISO>...``; writes results/2026-12-08c-coastal-surge/part6_split.csv.
"""

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from part4_setup import setup

spec, term = setup("a")
import numpy as np
import polars as pl
import project

from spec import DAMAGE, IDATA

panel = spec.build_panel()
MAIN = Path("data/idata/main_spec")
NEW_FEATURES = list(DAMAGE)
OLD_FEATURES = [f for f in DAMAGE if f not in (term, "has_lecz")]
rows = []
for iso in sys.argv[1:]:
    mine = panel.filter(pl.col("ISO") == iso).sort("year")
    now = mine.filter(pl.col("year") == project.NOW)
    cols = {f: mine[f].to_numpy() for f in NEW_FEATURES}
    for f in set(NEW_FEATURES) - project.WEATHER - {term}:
        cols[f] = np.full(mine.height, now[f][0])
    for part, old_path, new_path in (
        ("size", MAIN / "size_skewed_by_size_all.nc", IDATA / "size_skewed_by_size_all.nc"),
        ("chance", MAIN / "all_occurrence_b.nc", IDATA / "all_occurrence_b.nc"),
    ):
        extra = ("sigma", "spread_slope", "skew") if part == "size" else ()
        lin_old = project.Linear(old_path, panel, OLD_FEATURES, extra)
        lin_new = project.Linear(new_path, panel, NEW_FEATURES, extra)

        def pieces(lin, features):
            z = {f: (cols[f] - lin.mean[k]) / lin.sd[k] for k, f in enumerate(features)}
            out = {"country_effect": float(lin.country.sel(ISO=iso).mean()), "year_effect_2023": float(lin.year.mean())}
            beta = lin.beta.mean(axis=0)
            for k, f in enumerate(features):
                out[f] = float(beta[k] * z[f].mean())
            return out

        old, new = pieces(lin_old, OLD_FEATURES), pieces(lin_new, NEW_FEATURES)
        for key in dict.fromkeys([*old, *new]):
            rows.append(
                {
                    "ISO": iso,
                    "part": part,
                    "term": key,
                    "main": old.get(key, 0.0),
                    "with_a": new.get(key, 0.0),
                    "change": new.get(key, 0.0) - old.get(key, 0.0),
                }
            )
out = pl.DataFrame(rows)
out.write_csv(Path("results/2026-12-08c-coastal-surge/part6_split.csv"))
pl.Config.set_tbl_rows(200)
total = out.group_by("ISO", "part").agg(pl.col("main").sum(), pl.col("with_a").sum(), pl.col("change").sum())
print(total)
print(out.filter(pl.col("ISO") == sys.argv[1]).with_columns(pl.col(pl.Float64).round(3)))
