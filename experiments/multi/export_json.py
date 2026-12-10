"""
Country pack data for the artifact: one JSON file per country with everything the page draws (no pictures).

Needs ``country_series.py ISO`` and the driver split (``pack.py ISO`` runs the missing ones). Usage: ``pixi run python experiments/multi/export_json.py ISO``
Contains EM-DAT-derived recorded values: private use only.
"""

import json
import sys

from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import country_series as cs
import pack

OUT = Path("results/2026-12-08-artifact/data")
NAMES = pack.NAMES


def r(x: float, digits: int = 4) -> float:
    return float(np.round(x, digits)) if np.isfinite(x) else 0.0


def main(iso: str) -> None:
    pack.ensure(iso)
    lo = iso.lower()
    fit = pack.fit_table(iso)
    notes = [
        n.replace("**", "").replace("infx the recorded mean", "many times the recorded mean (nothing recorded)")
        for n in pack.flags(iso, fit)
    ]
    labels = cs.case_labels()
    years = list(range(2024, cs.LAST + 1))
    warming = {
        str(k): [round(float(cs.curves.climate_years.case_for(y, k)["warming"]), 2) for y in years] for k in cs.SSPS
    }
    out = {
        "iso": iso,
        "labels": {str(k): v for k, v in labels.items()},
        "warming": {"years": years, **warming},
        "flags": notes,
        "series": {},
    }
    for name in NAMES:
        past = pl.read_csv(cs.OUT / f"{lo}-{name}-yearly-record-vs-model.csv")
        fut = pl.read_csv(cs.OUT / f"{lo}-{name}-yearly-future.csv")
        cur = pl.read_csv(cs.OUT / f"{lo}-{name}-curves.csv")
        drv = pack.DRIVERS / (f"{lo}-drivers.csv" if name == "damage" else f"{lo}-{name}-drivers.csv")
        d = (
            pl.read_csv(drv)
            .filter(pl.col("metric") == "EAL", pl.col("year") == 2055, pl.col("ssp") == 2)
            .row(0, named=True)
        )
        qcols = ["q5", "q12", "q25", "q50", "q75", "q87", "q95", "mean"]
        sig = 4
        out["series"][name] = {
            "unit": cs.SERIES[name]["label"],
            "fit": {k: (r(v, 3) if isinstance(v, float) else v) for k, v in fit[name].items()},
            "past": {
                "year": past["year"].to_list(),
                "recorded": [r(v, sig) for v in past["recorded"]],
                **{c: [float(f"{v:.4g}") for v in past[c]] for c in qcols},
            },
            "future": {
                str(s): {"year": g["year"].to_list(), **{c: [float(f"{v:.4g}") for v in g[c]] for c in qcols}}
                for s in (0, *cs.SSPS)
                for g in [fut.filter(pl.col("ssp") == s).sort("year")]
            },
            "curves": [
                {
                    "year": int(x["year"]),
                    "ssp": 0 if int(x["year"]) == 2023 else int(x["ssp"]),
                    "q": x["quantity"],
                    "h": float(f"{x['headline']:.4g}"),
                    "lb": float(f"{x['perdraw_lb']:.4g}"),
                    "ub": float(f"{x['perdraw_ub']:.4g}"),
                }
                for x in cur.iter_rows(named=True)
            ],
            "drivers": {k: r(d[f"{k}_ratio"], 3) for k in ("population", "income", "rain", "cyclones")}
            | {"total": r(d["total_ratio"], 3)},
        }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{lo}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(path, path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1])
