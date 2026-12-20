"""
Task 13c, step 4: recorded cereal losses beside the drought-attributable part, for the fixed list of episodes. Checks only: nothing here is
used to choose between models.

Episodes: Morocco 2016, 2020, 2022, 2023, 2024; Zambia 2024; India 2002; Burkina Faso 2021; and the five largest recorded falls in cereal
production (ln deviation) of the other rows whose growing-season SPEI (cereal-area-weighted) is below -1.5.
Columns, all ln deviations (0 = normal; -0.10 is about -10%):
    recorded   from the trailing five-year mean (FAOSTAT), production / area / yield
    part       drought-attributable: g, this year's drought effect against normal weather (hazard part only, as B2)
    net        g - kappa x mean(g of the previous five years): the part comparable with the recorded deviation, whose baseline includes
               past droughts
    b3         the drought part of B3's model refitted on the same rows
share = part / recorded production deviation (medians). The fit includes these rows; B2 and B3's Morocco numbers came from refits without
Morocco 2019 onwards, so ``b3`` (same rows) is the like-for-like comparison.

Usage: ``pixi run python -I experiments/drought_structure/size_checks.py [fit name, default main]``
Output: results/2026-12-13-drought-structure/size_checks[_<fit>].csv
Also (15 Dec, coordinator): Morocco's years with a dry season (SPEI < -0.5 at sowing or in the growing season) or a recorded fall worse
than -0.3, the same columns, and Morocco's multipliers against the typical country. In the simulated Morocco test a 2022 loss of -0.71
was found (-0.50 to -0.83) when Morocco's other dry years lose about as much, and read as a shock (-0.03 to -0.13) when 2022 stands
alone. Output: size_checks_morocco[_<fit>].csv
"""

import importlib.util
import sys

from pathlib import Path

import numpy as np
import polars as pl

_spec = importlib.util.spec_from_file_location("fit", Path(__file__).resolve().parent / "fit.py")
fit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fit)  # type: ignore[union-attr]
jm = fit.jm
FIXED = [("MAR", y) for y in (2016, 2020, 2022, 2023, 2024)] + [("ZMB", 2024), ("IND", 2002), ("BFA", 2021)]


def main() -> None:
    kind = sys.argv[1] if len(sys.argv) > 1 else "main"
    data = fit.data_for(kind)
    store = fit.RESULTS / ("fits_" + fit.SAMPLER if fit.SAMPLER else "fits")  # 17 Dec: DROUGHT_SAMPLER=shared reads v10's fits_shared/
    out_dir = store if fit.SAMPLER else fit.RESULTS
    p = dict(np.load(store / f"{kind}.npz"))
    old = dict(np.load(store / "b3.npz"))
    rows = data["rows"].with_row_index("i")
    fixed = pl.DataFrame(FIXED, schema=["ISO", "year"], orient="row")
    largest = (
        rows.join(fixed, on=["ISO", "year"], how="anti").filter(pl.col("grow_crop") < -1.5).sort("d_prod").head(5).select("ISO", "year")
    )
    mar = rows.filter(pl.col("ISO") == "MAR", (pl.col("grow_crop") < -0.5) | (pl.col("pre_crop") < -0.5) | (pl.col("d_prod") < -0.3))
    episodes = [*FIXED, *largest.iter_rows()]
    out = []
    for iso, year in [*episodes, *(("MAR", y) for y in mar["year"].to_list() if ("MAR", y) not in FIXED)]:
        r = rows.filter(pl.col("ISO") == iso, pl.col("year") == year)
        if r.height == 0:
            out.append({"ISO": iso, "year": year, "note": "not in the panel"})
            continue
        r = r.to_dicts()[0]
        i = r["i"]
        now, lag = jm.effects(p, data["x"][i : i + 1], data["idx"][i : i + 1], data["cov"])
        g = now[:, 0]
        net = g - p["kappa"][:, None] * lag[:, 0]
        b = old["b"][:, data["idx"][i]] @ np.array([r["s"], r["d"]])
        note = "fixed list" if (iso, year) in FIXED else "largest falls" if (iso, year) in episodes else "Morocco, other dry year"
        row = {"ISO": iso, "year": year, "note": note}
        row |= {"spei_sowing": r["pre_crop"], "spei_growing": r["grow_crop"], "spei24": r["long_crop"]}
        row |= {f"recorded_{k}": r[f"d_{k}"] for k in ("prod", "area", "yield")}
        for name, v in (("part_prod", g.sum(1)), ("part_area", g[:, 0]), ("part_yield", g[:, 1]), ("net_prod", net.sum(1)), ("b3_prod", b)):
            s = fit.q(v)
            row |= {name: s["median"], f"{name}_lo": s["lo"], f"{name}_hi": s["hi"]}
        row["share"] = row["part_prod"] / r["d_prod"] if r["d_prod"] < 0 else None
        row["share_net"] = row["net_prod"] / r["d_prod"] if r["d_prod"] < 0 else None
        row["share_b3"] = row["b3_prod"] / r["d_prod"] if r["d_prod"] < 0 else None
        out.append(row)
    t = pl.DataFrame(out, infer_schema_length=None)
    tag = "" if kind == "main" else f"_{kind}"
    t.filter(pl.col("note") != "Morocco, other dry year").write_csv(out_dir / f"size_checks{tag}.csv")
    t.filter(pl.col("ISO") == "MAR").sort("year").write_csv(out_dir / f"size_checks_morocco{tag}.csv")
    c = list(data["iso"]).index("MAR")
    for o in jm.KINDS:  # Morocco's multiplier in SD of the spread between countries, from the typical country with its covariates
        z = (np.log(p[f"mult_{o}"][:, c]) - p[f"beta_{o}"] @ data["cov"][c]) / p[f"m_sd_{o}"]
        print(f"Morocco {o} multiplier: {fit.q(np.log(p[f'mult_{o}'][:, c]))}, SD from the typical country {fit.q(z)}")
    with pl.Config(tbl_rows=60, tbl_cols=40, tbl_width_chars=320, float_precision=2):
        print(t)


if __name__ == "__main__":
    main()
