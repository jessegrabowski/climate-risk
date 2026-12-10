"""
Task 7 Dec, step 3: the Laos weather-only change of the expected yearly loss from 2023 to 2030 (SSP2) on the main spec (spec v2).

(a) the hazard inputs of the two cases as fed to the model, beside the CMIP6 change that moved them;
(b) one hazard at a time from 2023 to 2030 conditions (others at 2023), then one at a time back (others at 2030);
(c) the same split by model part: expected count, chance of a priced loss, expected size, and expected loss (their product).

Population and income stay at 2023. Same case, climate-model pairing and draws as ``experiments/fiscal/baseline_check.py``.

Usage: ``pixi run python experiments/laos_jump/run.py``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fiscal"))
sys.path.insert(0, str(HERE.parent / "prior_predictive"))

import baseline_check
import curves
import design as d

OUT = Path("results/2026-12-07-laos-jump")
ISO, YEAR, SSP = "LAO", 2030, 2
SPEC_V2_COUNTS = Path("data/idata/spec-v2/frequency_linear_all.nc")
RAIN, TC, TC_RAIN, FLOW = curves.scenarios.RAIN, curves.scenarios.TC, curves.scenarios.TC_RAIN, curves.scenarios.FLOW
HAZARDS = [RAIN, TC, TC_RAIN, FLOW]


def setup():
    loaded = curves.Curves(baseline_check.COUNTRIES)
    case, picked, ratios = loaded.climate(YEAR, SSP)
    years, observed, _ = loaded.observed(ISO)
    warm, dz, relative, factor = curves.scenarios.shift_weather(
        case,
        ISO,
        observed,
        picked,
        {"median": ratios["median"], "p05": ratios["p05"], "p95": ratios["p95"]},
        "central",
        0.0,
    )
    counts = curves.scenarios.Linear(SPEC_V2_COUNTS, loaded.panel, d.LINEAR, ("psi",))
    curves.scenarios.check_standardisation(counts, loaded.panel)
    return loaded, counts, years, observed, warm, dz, relative, factor


def metrics(loaded, counts, columns: dict) -> dict:
    dist = loaded.damage(ISO, columns)
    shape = np.broadcast_shapes(dist["mu"].shape, dist["p"].shape)
    p = np.broadcast_to(dist["p"], shape)
    size = np.broadcast_to(curves.tail.expected_size(dist), shape)
    eta = counts(ISO, columns)
    count = counts.extra["psi"][:, None] * d.count_mean(eta)
    return {
        "expected_count": float(count.mean(axis=1).mean()),
        "chance_priced": float(p.mean(axis=1).mean()),
        "expected_size_kusd": float(size.mean(axis=1).mean()),
        "eal_kusd": float((p * size).mean(axis=1).mean()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    loaded, counts, years, observed, warm, dz, relative, factor = setup()
    base = metrics(loaded, counts, observed)
    full = metrics(loaded, counts, warm)
    panel_lao = loaded.panel.filter(pl.col("ISO") == ISO).sort("year")
    sd_lao = {h: float(panel_lao[h].std()) for h in HAZARDS}

    # (a) inputs as fed to the model, per hazard: mean and 90th percentile over the weather years (median over draws).
    rows = []
    cmip = {
        RAIN: {"cmip6_relative_change": float(np.median(relative)), "cmip6_dz_within_country_sd": float(np.median(dz))},
        TC: {"cmip6_relative_change": factor - 1, "cmip6_dz_within_country_sd": None},
        TC_RAIN: {"cmip6_relative_change": float(np.median(relative)), "cmip6_dz_within_country_sd": None},
        FLOW: {"cmip6_relative_change": None, "cmip6_dz_within_country_sd": None},
    }
    for h in HAZARDS:
        before = np.broadcast_to(observed[h], (curves.scenarios.DRAWS, len(years)))
        after = np.broadcast_to(warm[h], before.shape)
        row = {"kind": "input", "hazard": h}
        for label, x in (("2023", before), ("2030", after)):
            row[f"mean_{label}"] = float(np.median(x.mean(axis=1)))
            row[f"p90_{label}"] = float(np.median(np.quantile(x, 0.9, axis=1)))
        row["input_change_mean"] = row["mean_2030"] - row["mean_2023"]
        row["input_change_in_model_sd"] = float(
            np.median((after - before).mean(axis=1))
            / (counts.sd[counts.features.index(h)] if h in counts.features else np.nan)
        )
        row |= cmip[h]
        rows.append(row)
    # Implied relative change of the physical variable behind each input.
    raw = curves.scenarios.raw_hazards().filter(pl.col("ISO") == ISO)
    rain_mean, rain_sd = float(raw[RAIN].mean()), float(raw[RAIN].std())
    storm_mm_before = np.expm1(observed[TC_RAIN]) * 100
    storm_mm_after = np.expm1(np.broadcast_to(warm[TC_RAIN], (curves.scenarios.DRAWS, len(years)))) * 100
    storm_rows = storm_mm_before > 0
    implied = {
        RAIN: float(np.median(dz)) * float(panel_lao[RAIN].std()) * rain_sd / float(panel_lao[RAIN].std()) / rain_mean
        if False
        else float(np.median(dz)) * rain_sd / rain_mean,
        TC: float(np.median(np.broadcast_to(warm[TC], (len(years),)).sum() / observed[TC].sum() - 1)),
        TC_RAIN: float(np.median(storm_mm_after[:, storm_rows].sum(axis=1) / storm_mm_before[storm_rows].sum() - 1)),
    }
    for row in rows:
        row["implied_relative_change_of_physical_variable"] = implied.get(row["hazard"])
    # (b) one at a time.
    rows.append({"kind": "all_hazards_2030", "hazard": "all", **{f"ratio_{k}": full[k] / base[k] for k in base}})
    for h in HAZARDS:
        forward = {**observed, h: warm[h]}
        backward = {**warm, h: observed[h]}
        fm, bm = metrics(loaded, counts, forward), metrics(loaded, counts, backward)
        rows.append({"kind": "from_2023_move_one", "hazard": h, **{f"ratio_{k}": fm[k] / base[k] for k in base}})
        rows.append({"kind": "from_2030_move_one_back", "hazard": h, **{f"ratio_{k}": full[k] / bm[k] for k in base}})
    table = pl.DataFrame(rows, infer_schema_length=None)
    table.write_csv(OUT / "laos-jump-2026-12-07.csv", float_precision=4)
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=250):
        print(table)


if __name__ == "__main__":
    main()
