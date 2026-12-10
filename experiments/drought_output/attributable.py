"""
Task 9 Dec, tracks B1-B2 (10 Dec): slopes beyond the pooled parameter, and drought-attributable loss.

Same model, sets, outcomes and sampler as ``model.py`` / ``predict.py`` (no model change); this script only reads more out of the posterior.
Slopes stored per outcome and hazard set (all terms):
    average   the mean of the country slopes b[c,k] over countries (the identified pooled slope; ``b_mu`` alone is only identified up to the
              income and aridity offsets), with 89% interval and P(slope > 0)
    cell      the same average within each income group x aridity tercile
    country   each country's slope
Drought-attributable loss of a year = (expected output with the observed hazard) - (expected output with every hazard term at its
no-drought reference, z = 0), as a share of output: 1 - exp(sum_k b[c,k] h[c,k]). The country intercept, the year effect and the noise
are the same in both and cancel, so no floor-versus-intercept choice is needed; the floored version (per posterior draw, max(0, .)) and the
unfloored one are both reported. In % of GDP: x the share of agriculture in GDP (as ``predict.py``); herd: livestock units lost x price
per unit as % of GDP.
Modes: ``loss`` (all countries 1981-2023 fit; slopes, case-country attributable losses, return levels as in ``predict.py``, Morocco 2016) and
``morocco`` (refit without Morocco 2019-2024 as in ``predict.py``; attributable loss 2019-2024 beside the recorded deviation minus Morocco's
normal-year offset a).

Usage: ``pixi run python -I experiments/drought_output/attributable.py loss|morocco`` (heavy; coordinator slot first)
Output: results/2026-12-09-drought-output/attrib_*.csv and slopes_average.csv, slopes_cells.csv, slopes_country.csv
"""

import gc
import importlib.util
import logging
import sys

from pathlib import Path

import numpy as np
import polars as pl

_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("output_predict", _here / "predict.py")
p = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p)  # type: ignore[union-attr]
m = p.m
RESULTS = p.RESULTS
CASES = p.CASES
PAUSE = Path("/home/jan/work/coord/pause-drought")  # exists = Geospatial needs the slot: stop cleanly between fits
FILES = (
    "slopes_average.csv",
    "slopes_cells.csv",
    "slopes_country.csv",
    "attrib_country_year.csv",
    "attrib_return_levels.csv",
    "attrib_morocco_2016.csv",
)
_log = logging.getLogger("attributable")


def summarize(x: np.ndarray) -> dict:
    lo, hi = m.interval(x)
    return {"mean": float(x.mean()), "lo": lo, "hi": hi, "p_positive": float((x > 0).mean())}


def slope_tables(idata, d: pl.DataFrame, outcome: str, hazard_set: str) -> tuple[list, list, list]:
    seen = list(idata.attrs["countries"])
    b = p.draw_thin(idata, "b")  # draws, countries, terms
    first = d.group_by("ISO").first().sort("ISO")
    assert list(first["ISO"]) == seen
    income, aridity = first["income_group"].to_numpy(), first["aridity_tercile"].to_numpy()
    avg, cells, ctry = [], [], []
    for k, term in enumerate(m.SETS[hazard_set]):
        base = {"outcome": outcome, "set": hazard_set, "term": term}
        avg.append({**base, **summarize(b[:, :, k].mean(axis=1))})
        for g in np.unique(income):
            for r in np.unique(aridity):
                sel = (income == g) & (aridity == r)
                if sel.sum() >= 3:
                    cells.append(
                        {
                            **base,
                            "income": g,
                            "aridity": r,
                            "countries": int(sel.sum()),
                            **summarize(b[:, sel, k].mean(axis=1)),
                        }
                    )
        for c, iso in enumerate(seen):
            ctry.append({**base, "ISO": iso, **summarize(b[:, c, k])})
    return avg, cells, ctry


def write(name: str, rows: list) -> None:
    pl.DataFrame(rows).write_csv(RESULTS / name)


def loss() -> None:
    table = pl.read_parquet(p.PROCESSED / "country_year.parquet")
    hazards = pl.read_parquet(p.PROCESSED / "hazards.parquet")
    info = p.share_and_prices(table)
    base = m.panel()
    avg, cells, ctry, years_rows, ret_rows, m16 = [
        pl.read_csv(RESULTS / f).to_dicts() if (RESULTS / f).exists() else [] for f in FILES
    ]
    finished = {(x["outcome"], x["set"]) for x in avg}
    rng = np.random.default_rng(7)
    for outcome in m.MAIN:
        for hazard_set in m.SETS:
            if (outcome, hazard_set) in finished:
                continue
            if PAUSE.exists():
                _log.info(
                    "pause file present: stopping before %s %s; finished %d fits", outcome, hazard_set, len(finished)
                )
                return
            cols = m.terms(hazard_set, False)
            d = m.rows_for(base, outcome, "full", hazard_set)
            idata = m.fit(d, outcome, "full", cols)
            a_, c_, k_ = slope_tables(idata, d, outcome, hazard_set)
            avg += [
                {**x, "divergences": idata.attrs["divergences"], "max_rhat_slope": idata.attrs["rhat_slope"]}
                for x in a_
            ]
            cells += c_
            ctry += k_
            seen = list(idata.attrs["countries"])
            b_all = p.draw_thin(idata, "b")
            for iso in CASES:
                if iso not in seen:
                    continue
                b = b_all[:, seen.index(iso), :]
                inf = info.filter(pl.col("ISO") == iso).to_dicts()[0]
                scale = (
                    inf["lu_level"] * inf["price_per_lu"] / inf["gdp"]
                    if outcome == "o5"
                    else inf["share_o4" if outcome == "o4" else "share_o1"]
                )
                hz = hazards.filter(pl.col("ISO") == iso).drop_nulls(cols).sort("year")
                h_obs = hz.select(cols).to_numpy()
                eff = h_obs @ b.T  # years, draws: attributable log effect
                frac = 1 - np.exp(eff)
                for i, year in enumerate(hz["year"].to_list()):
                    lo, hi = m.interval(frac[i])
                    years_rows.append(
                        {
                            "outcome": outcome,
                            "set": hazard_set,
                            "ISO": iso,
                            "year": year,
                            "attributable_pct_of_sector": float(100 * np.maximum(0, frac[i]).mean()),
                            "attributable_pct_of_sector_unfloored": float(100 * frac[i].mean()),
                            "lo_unfloored": 100 * lo,
                            "hi_unfloored": 100 * hi,
                            "pct_gdp": float(100 * scale * np.maximum(0, frac[i]).mean()),
                            "pct_gdp_unfloored": float(100 * scale * frac[i].mean()),
                            "p_loss": float((frac[i] > 0).mean()),
                        }
                    )
                rho = float(np.corrcoef(h_obs[:, 0], h_obs[:, 1])[0, 1]) if len(cols) == 2 else 0.0
                h = p.simulate_hazards(cols, rho, rng)
                lossy = 100 * scale * np.maximum(0.0, 1 - np.exp((h * b[:, None, :]).sum(axis=2)))
                row = {
                    "outcome": outcome,
                    "set": hazard_set,
                    "ISO": iso,
                    "scale_pct_gdp": 100 * scale,
                    "simulated_mean": float(lossy.mean()),
                }
                for T in p.RETURNS:
                    row[f"return_{T}"] = float(np.quantile(lossy, 1 - 1 / T))
                    row[f"return_{T}_lo"], row[f"return_{T}_hi"] = m.interval(np.quantile(lossy, 1 - 1 / T, axis=1))
                for w in (3, 5):
                    cz = np.concatenate([np.zeros((p.DRAWS, 1)), np.cumsum(lossy, axis=1)], axis=1)
                    worst = (cz[:, w:] - cz[:, :-w]).max(axis=1)
                    row[f"worst_{w}yr"] = float(np.median(worst))
                    row[f"worst_{w}yr_lo"], row[f"worst_{w}yr_hi"] = m.interval(worst)
                ret_rows.append(row)
                if iso == "MAR":
                    y16 = hz.filter(pl.col("year") == 2016).select(cols).to_numpy()[0]
                    f16 = 1 - np.exp(b @ y16)
                    m16.append(
                        {
                            "outcome": outcome,
                            "set": hazard_set,
                            "pct_of_sector": float(100 * f16.mean()),
                            "pct_gdp": float(100 * scale * f16.mean()),
                            "report_pct_gdp": 3.0,
                            "report_pct_agri": 30.0,
                            "p_loss": float((f16 > 0).mean()),
                        }
                    )
            del idata
            gc.collect()
            _log.info("attributable loss %s %s done", outcome, hazard_set)
            for name, rows in (
                ("slopes_average.csv", avg),
                ("slopes_cells.csv", cells),
                ("slopes_country.csv", ctry),
                ("attrib_country_year.csv", years_rows),
                ("attrib_return_levels.csv", ret_rows),
                ("attrib_morocco_2016.csv", m16),
            ):
                write(name, rows)


def morocco() -> None:
    table = pl.read_parquet(p.PROCESSED / "country_year.parquet")
    hazards = pl.read_parquet(p.PROCESSED / "hazards.parquet").drop("aridity", "aridity_tercile")
    mar = p.morocco_trend(table)
    base = m.panel()
    path = RESULTS / "attrib_morocco_test.csv"
    rows = pl.read_csv(path).to_dicts() if path.exists() else []
    finished = {(x["outcome"], x["set"]) for x in rows}
    for outcome in m.MAIN:
        col = f"{outcome}_full"
        train = pl.concat(
            [
                base.filter(pl.col("ISO") != "MAR"),
                base.filter(pl.col("ISO") == "MAR", pl.col("year") <= p.LAST_TRAIN_MOROCCO)
                .drop(col)
                .join(mar.select("year", col), on="year", how="left"),
            ],
            how="diagonal_relaxed",
        )
        test = (
            mar.select("year", col)
            .join(hazards.filter(pl.col("ISO") == "MAR"), on="year")
            .filter(pl.col("year") > p.LAST_TRAIN_MOROCCO)
        )
        for hazard_set in m.SETS:
            if (outcome, hazard_set) in finished:
                continue
            if PAUSE.exists():
                _log.info(
                    "pause file present: stopping before %s %s; finished %d fits", outcome, hazard_set, len(finished)
                )
                return
            cols = m.terms(hazard_set, False)
            idata = m.fit(m.rows_for(train, outcome, "full", hazard_set), outcome, "full", cols)
            k = list(idata.attrs["countries"]).index("MAR")
            a, b = p.draw_thin(idata, "a")[:, k], p.draw_thin(idata, "b")[:, k, :]
            for r in test.drop_nulls([col, *cols]).iter_rows(named=True):
                eff = b @ np.array([r[c] for c in cols])
                frac = 1 - np.exp(eff)
                lo, hi = m.interval(frac)
                recorded_loss = 1 - np.exp(
                    r[col] - float(a.mean())
                )  # recorded deviation net of Morocco's normal-year offset
                rows.append(
                    {
                        "outcome": outcome,
                        "set": hazard_set,
                        "year": r["year"],
                        "recorded_deviation": r[col],
                        "recorded_loss_pct_net_of_offset": 100 * recorded_loss,
                        "attributable_pct_mean": float(100 * frac.mean()),
                        "attributable_lo": 100 * lo,
                        "attributable_hi": 100 * hi,
                        "ratio_predicted_to_recorded": float(frac.mean() / recorded_loss)
                        if recorded_loss != 0
                        else float("nan"),
                        "recorded_inside_89": lo <= recorded_loss <= hi,
                    }
                )
            del idata
            gc.collect()
            _log.info("attributable morocco %s %s done", outcome, hazard_set)
            write("attrib_morocco_test.csv", rows)
            finished.add((outcome, hazard_set))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    (morocco if sys.argv[1:] == ["morocco"] else loss)()
