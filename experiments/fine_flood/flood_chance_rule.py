"""
Per-country rule for showing a flood-chance map in the Country Outlook (10 Dec 2026). The rule was written into
results/2026-12-08-fine-flood/summary-north-africa-iberia-2026-12-10.md before this ran. Applies it to every fitted unit and every country.
Output: results/2026-12-08-fine-flood/flood_chance_rule_units.csv and flood_chance_rule_countries.csv
Usage: ``pixi run python -I experiments/fine_flood/flood_chance_rule.py``
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import map_gate as mg

OUT = Path("data/processed/fine_flood")
SEA = [
    "LAO",
    "KHM",
    "VNM",
    "THA",
    "MMR",
    "MYS_U0",
    "MYS_U1",
    "PHL_U0",
    "PHL_U1",
    "IDN_U0",
    "IDN_U1",
    "IDN_U2",
    "IDN_U3",
]
FITTED = {  # unit -> tag of the fit files; SEA units: refit with the automatic units (tag _auto, 10 Dec); North Africa and Iberia: _nafr_gsw
    **{u: "_auto" for u in SEA},
    **{u: "_nafr_gsw" for u in ["TUN", "MAR", "ESP_MAIN", "PRT_MAIN", "EGY", "DZA_W", "DZA_E", "SDN_N", "SDN_S"]},
    **{u: "_outlook" for u in ["IND_U0", "IND_U1", "IND_U2", "IND_U3", "PAK"]},  # 21 Dec
    "TCD": "_outlook_tcd",  # 21 Dec: 22 footprints, so the gate asks for a fit (fitted alone)
}
COUNT_ONLY = ["BFA", "BDI"]  # 21 Dec: fewer floods than the gate asks for, so no fit was run; only the count is judged
NO_FOOTPRINTS = ["TLS", "LBY_W", "LBY_E"]
# islands merged into the mainland unit by the automatic rule but not covered by the fit grid: their people count as no data
ISLANDS = {"ESP_MAIN": ["esp_can"], "PRT_MAIN": ["prt_mad", "prt_azo"]}
COUNTRIES = {
    "LAO": ["LAO"],
    "KHM": ["KHM"],
    "VNM": ["VNM"],
    "THA": ["THA"],
    "MMR": ["MMR"],
    "MYS": ["MYS_U0", "MYS_U1"],
    "PHL": ["PHL_U0", "PHL_U1"],
    "TLS": ["TLS"],
    "IDN": ["IDN_U0", "IDN_U1", "IDN_U2", "IDN_U3"],
    "MAR": ["MAR"],
    "TUN": ["TUN"],
    "ESP": ["ESP_MAIN"],
    "PRT": ["PRT_MAIN"],
    "EGY": ["EGY"],
    "DZA": ["DZA_W", "DZA_E"],
    "SDN": ["SDN_N", "SDN_S"],
    "LBY": ["LBY_W", "LBY_E"],
    "IND": ["IND_U0", "IND_U1", "IND_U2", "IND_U3"],
    "PAK": ["PAK"],
    "TCD": ["TCD"],
    "BFA": ["BFA"],
    "BDI": ["BDI"],
}


def extra_people(unit: str, on_grid: float) -> float:
    """People of the unit that have no pixels on the fit grid: islands merged by the rule, or districts labelled to the unit but off its grid."""
    if unit in ISLANDS:
        return float(
            sum(np.load(OUT / f"pixel_exposure_{i}.npz")["population"].astype("float64").sum() for i in ISLANDS[unit])
        )
    if "_U" in unit:
        lab = pd.read_csv(c.RESULTS / f"auto_units_{unit.split('_')[0]}.csv")
        sh = (
            pd.concat([pd.read_csv(c.RESULTS / f"district_shares{t}.csv") for t in ("", "_nafr", "_outlook")])
            .drop_duplicates("gid")
            .set_index("gid")
        )
        return max(float(sh["pop2020"].reindex(lab[lab.unit == unit].gid).sum()) - on_grid, 0.0)
    return 0.0


MIN_POP_SHARE = mg.SHOW_POP_SHARE


def main() -> None:
    rows = []
    for unit in [*FITTED, *NO_FOOTPRINTS, *COUNT_ONLY]:
        e = np.load(OUT / f"pixel_exposure_{unit.lower()}.npz")
        pop = e["population"].astype("float64")
        r = dict(unit=unit, country=unit.split("_")[0], population=float(pop.sum()))
        if unit in NO_FOOTPRINTS:
            r.update(
                events=0,
                n_districts=len(np.unique(e["district"][e["district"] > 0])),
                top_ratio=np.nan,
                district_check=False,
                filled_pop_share=np.nan,
                nodata_pop_share=1.0,
                verdict="fail",
                code="NO_FOOTPRINTS",
                reason="NO_FOOTPRINTS",
            )
            rows.append(r)
            continue
        if unit in COUNT_ONLY:
            n = int(np.load(OUT / f"abs2_tables_{unit.lower()}.npz")["n_events"])
            assert n < mg.MIN_EVENTS, (unit, n, "has enough floods: run the fit")
            code = "FEW_FOOTPRINTS" if n else "NO_FOOTPRINTS"
            ndist = len(np.unique(e["district"][e["district"] > 0]))
            r.update(events=n, n_districts=ndist, top_ratio=np.nan, district_check=False, filled_pop_share=np.nan, nodata_pop_share=np.nan, verdict="fail", code=code, reason=code)  # fmt: skip
            rows.append(r)
            continue
        tag = FITTED[unit]
        s = pd.read_csv(c.RESULTS / f"abs2-summary{tag}.csv").set_index("iso").loc[unit]
        cv = pd.read_csv(c.RESULTS / f"abs2-crossval{tag}.csv").set_index("iso").loc[unit]
        st = np.load(OUT / f"flood_probability_v2_{unit.lower()}{tag}.npz")["status"]
        extra = extra_people(unit, float(pop.sum()))
        tot = pop.sum() + extra
        r["population"] = float(tot)
        filled = float(pop[st == 2].sum() / tot)
        nodata = float((pop[st == 3].sum() + extra) / tot)
        dist = e["district"]
        ndist = len(np.unique(dist[dist > 0]))
        ev = mg.Evidence(int(s["events"]), ndist, float(s["top_ratio"]), float(cv["lo89"]), filled, nodata)
        ok, code, codes = mg.gate(ev)
        r.update(
            events=ev.events,
            n_districts=ndist,
            top_ratio=ev.top_ratio,
            district_check=bool(cv["passes"]),
            filled_pop_share=filled,
            nodata_pop_share=nodata,
            verdict="pass" if ok else "fail",
            code=code,
            reason="; ".join(codes) if codes else "OK",
        )
        rows.append(r)
    units = pd.DataFrame(rows)
    units.to_csv(c.RESULTS / "flood_chance_rule_units.csv", index=False)
    crow = []
    for iso, us in COUNTRIES.items():
        sub = units[units.unit.isin(us)]
        big = sub[sub.population >= MIN_POP_SHARE * sub.population.sum()]
        passing = sub[sub.verdict == "pass"]
        ok = bool((big.verdict == "pass").all())
        why = (
            "OK"
            if ok
            else "; ".join(
                f"{u}: {rr}" for u, rr in zip(big[big.verdict == "fail"].unit, big[big.verdict == "fail"].reason)
            )
        )
        hc = big[big.verdict == "fail"].code.iloc[0] if not ok else "OK"
        crow.append(
            dict(
                country=iso,
                units=",".join(us),
                footprints=int(sub.events.max()) if len(sub) else 0,
                footprints_by_unit=",".join(f"{u}:{int(n)}" for u, n in zip(sub.unit, sub.events)),
                top_ratio=",".join(f"{x:.2f}" for x in sub.top_ratio.fillna(np.nan)),
                district_check=",".join(str(b) for b in sub.district_check),
                filled_pop_share=float((sub.filled_pop_share.fillna(0) * sub.population).sum() / sub.population.sum()),
                passing_units=",".join(passing.unit),
                verdict="pass" if ok else "fail",
                code=hc,
                reason=why,
            )
        )
    ctry = pd.DataFrame(crow)
    ctry.to_csv(c.RESULTS / "flood_chance_rule_countries.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_columns", 20)
    print(units.round(2).to_string())
    print(ctry[["country", "footprints_by_unit", "verdict", "passing_units", "reason"]].to_string())


if __name__ == "__main__":
    main()
