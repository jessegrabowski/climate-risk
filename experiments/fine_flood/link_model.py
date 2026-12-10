"""
Link test (task 8 Dec e), step 2: does satellite flooding explain which regions get a recorded flood?

Rows are (satellite flood event, ADM1 region) from ``link_table.py`` with at least MIN_COVER of the region observed. The outcome
is 1 when an EM-DAT flood of that country names the region (an ADM1 unit, or the parent of a named ADM2 unit) and its dates
overlap the satellite event's dates, widened by MARGIN_DAYS. Floods that name no unit cannot be placed and are counted apart.

Models (logit, errors clustered by satellite event): baseline = log region population + country; test = baseline + log(1 +
flooded population). Held-out score: area under the ROC curve over the rows of 30% of the satellite events (20 splits), and
leaving one country out (no country terms). Placebo: the EM-DAT dates shifted by one year, either way.

Usage: ``pixi run python -I experiments/fine_flood/link_model.py``
Output: results/2026-12-08-fine-flood/link-{coefficients,auc,summary}-2026-12-08.csv
"""

import sys
import warnings

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import statsmodels.api as sm

from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk.data_functions.emdat_processing import event_units, load_emdat_events

OUT = Path("data/processed/fine_flood")
ISOS = ["LAO", "KHM", "VNM", "THA"]
MIN_COVER = 0.2
MARGIN_DAYS = 14
N_SPLITS = 20
SEED = 20261209
Z89 = 1.598


def emdat_floods() -> tuple[list[dict], int]:
    events = load_emdat_events(c.CACHE)
    floods = events.filter(
        (pl.col("ISO").is_in(ISOS))
        & (pl.col("Disaster Type") == "Flood")
        & pl.col("date").dt.year().is_between(*c.YEARS)
    )
    units = event_units(floods).group_by("DisNo.").agg(pl.col("gid"), pl.col("admin_level"))
    unit_map = {r["DisNo."]: list(zip(r["gid"], r["admin_level"])) for r in units.iter_rows(named=True)}
    out, unplaced = [], 0
    for r in floods.iter_rows(named=True):
        start = r["date"]
        end_year, end_month, end_day = r["End Year"] or start.year, r["End Month"] or start.month, r["End Day"]
        if end_day is None:
            end = date(end_year + (end_month == 12), end_month % 12 + 1, 1) - timedelta(days=1)
        else:
            end = date(end_year, end_month, end_day)
        regions = set()
        for gid, level in unit_map.get(r["DisNo."], []):
            if level == 1:
                regions.add(gid)
            elif level == 2:
                regions.add(gid.rsplit(".", 1)[0] + "_1")
        if not regions:
            unplaced += 1
            continue
        out.append(dict(disno=r["DisNo."], iso=r["ISO"], start=start, end=end, regions=regions))
    return out, unplaced


def label(table: pl.DataFrame, floods: list[dict], shift_days: int = 0) -> tuple[np.ndarray, int]:
    """Outcome per row, and the number of EM-DAT floods that matched at least one row."""
    y = np.zeros(table.height, dtype=int)
    gids, isos = table["gid"].to_numpy(), table["iso"].to_numpy()
    s = np.array([date(int(x[:4]), int(x[4:6]), int(x[6:])) for x in table["start"]])
    e = np.array([date(int(x[:4]), int(x[4:6]), int(x[6:])) for x in table["end"]])
    matched = 0
    for f in floods:
        lo = f["start"] + timedelta(days=shift_days - MARGIN_DAYS)
        hi = f["end"] + timedelta(days=shift_days + MARGIN_DAYS)
        rows = (isos == f["iso"]) & (s <= hi) & (e >= lo) & np.isin(gids, list(f["regions"]))
        if rows.any():
            matched += 1
            y[rows] = 1
    return y, matched


def design(df: pl.DataFrame, names: list[str], country: bool, isos: list[str] | None = None) -> np.ndarray:
    cols = [df[n].to_numpy().astype(float) for n in names]
    if country:
        present = [k for k in ISOS if k in set(df["iso"].to_list())] if isos is None else isos
        cols += [(df["iso"].to_numpy() == k).astype(float) for k in present[1:]]
    return sm.add_constant(np.column_stack(cols), has_constant="add")


def fit(df, y, names, country, cluster=None):
    model = sm.Logit(y, design(df, names, country))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cluster is not None:
            return model.fit(disp=0, maxiter=100, cov_type="cluster", cov_kwds={"groups": cluster})
        return model.fit(disp=0, maxiter=100)


def main() -> None:
    rng = np.random.default_rng(SEED)
    table = pl.read_parquet(OUT / "link_region_events.parquet")
    table = table.with_columns(
        (pl.col("observed_km2") / pl.col("region_area_km2")).alias("coverage"),
        pl.col("flooded_pop").add(1).log().alias("lflood_pop"),
        pl.col("region_pop").add(1).log().alias("lpop"),
        (pl.col("flooded_km2") / pl.col("observed_km2")).alias("flooded_share"),
    ).filter(pl.col("coverage") >= MIN_COVER)
    table = table.with_columns(pl.col("flooded_share").mul(1000).add(1).log().alias("lshare"))
    floods, unplaced = emdat_floods()
    y, matched = label(table, floods)
    summary = [
        dict(item="region-event rows (coverage >= 20%)", value=table.height),
        dict(item="satellite events", value=table["dfo"].n_unique()),
        dict(item="EM-DAT floods 2000-2018 placed at ADM1/ADM2", value=len(floods)),
        dict(item="EM-DAT floods with no placed unit (left out)", value=unplaced),
        dict(item="placed floods matching at least one row", value=matched),
        dict(item="positive rows", value=int(y.sum())),
    ]
    for iso in ISOS:
        m = (table["iso"] == iso).to_numpy()
        summary.append(dict(item=f"{iso}: rows / positive rows", value=f"{int(m.sum())} / {int(y[m].sum())}"))
    for shift in (-365, 365):
        yp, mp = label(table, floods, shift)
        summary.append(
            dict(
                item=f"placebo, EM-DAT dates shifted {shift} days: positive rows / matched floods",
                value=f"{int(yp.sum())} / {mp}",
            )
        )
    pl.DataFrame(summary).write_csv(c.RESULTS / "link-summary-2026-12-08.csv")
    print(pl.DataFrame(summary), flush=True)

    cluster = table["dfo"].to_numpy()
    coefficients = []
    sd = {n: float(table[n].std()) for n in ("lflood_pop", "lshare", "lpop")}

    def record(name, result, names, outcome):
        for i, term in enumerate(
            ["const"] + names + [f"country_{k}" for k in ISOS[1:]][: len(result.params) - 1 - len(names)]
        ):
            if term in names:
                b, s = float(result.params[i]), float(result.bse[i])
                coefficients.append(
                    dict(
                        outcome=outcome,
                        model=name,
                        term=term,
                        coef=b,
                        se=s,
                        lo89=b - Z89 * s,
                        hi89=b + Z89 * s,
                        per_sd=b * sd[term],
                    )
                )

    specs = {
        "baseline": (["lpop"], True),
        "flood_pop": (["lflood_pop", "lpop"], True),
        "flood_pop_share": (["lflood_pop", "lshare", "lpop"], True),
        "flood_share": (["lshare", "lpop"], True),
    }
    for outcome, yy in (
        ("recorded", y),
        ("placebo_minus1y", label(table, floods, -365)[0]),
        ("placebo_plus1y", label(table, floods, 365)[0]),
    ):
        for name, (names, country) in specs.items():
            if yy.sum() < 10:
                continue
            record(name, fit(table, yy, names, country, cluster), names, outcome)
    coef = pl.DataFrame(coefficients)
    coef.write_csv(c.RESULTS / "link-coefficients-2026-12-08.csv")
    print(
        coef.select(
            "outcome",
            "model",
            "term",
            pl.col("coef").round(3),
            pl.col("lo89").round(3),
            pl.col("hi89").round(3),
            pl.col("per_sd").round(3),
        ),
        flush=True,
    )

    # held-out AUC by satellite events, and leaving one country out
    auc = []
    events = np.unique(cluster)
    for split in range(N_SPLITS):
        held = set(events[rng.random(len(events)) < 0.3].tolist())
        test = np.isin(cluster, list(held))
        if y[test].sum() == 0 or y[~test].sum() == 0 or y[test].sum() == test.sum():
            continue
        for name, (names, country) in specs.items():
            r = fit(table.filter(pl.Series(~test)), y[~test], names, country)
            p = design(table.filter(pl.Series(test)), names, country) @ r.params
            auc.append(
                dict(
                    holdout="event",
                    split=split,
                    model=name,
                    held=iso_or_all(None),
                    auc=float(roc_auc_score(y[test], p)),
                )
            )
    for iso in ISOS:
        test = (table["iso"] == iso).to_numpy()
        if y[test].sum() == 0:
            continue
        for name, (names, _) in specs.items():
            if name == "baseline":
                names_ = ["lpop"]
            else:
                names_ = names
            r = fit(table.filter(pl.Series(~test)), y[~test], names_, False)
            p = design(table.filter(pl.Series(test)), names_, False) @ r.params
            auc.append(dict(holdout="country", split=-1, model=name, held=iso, auc=float(roc_auc_score(y[test], p))))
    auc_df = pl.DataFrame(auc)
    auc_df.write_csv(c.RESULTS / "link-auc-2026-12-08.csv")
    print(
        auc_df.group_by("holdout", "held", "model")
        .agg(pl.col("auc").mean().round(3), pl.len().alias("n"))
        .sort("holdout", "held", "model"),
        flush=True,
    )


def iso_or_all(x):
    return "all" if x is None else x


if __name__ == "__main__":
    main()
