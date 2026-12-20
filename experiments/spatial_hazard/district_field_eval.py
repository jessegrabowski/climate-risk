"""
Part 1 evaluation (10 Dec (b) task, amendments 1 to 3). Rules fixed before any fit:
* Test: named floods 2013-2018 (district or province named; EM-DAT). Score of a key for an event naming the districts U in country c = log(key mass in U / key mass in c).
  Gain = mean of (score of key - score of K0 = population 2005), standard error from events. K3 replaces K0 in a country only if its gain exceeds 2 standard errors in that
  country AND the pooled gain exceeds 2 standard errors AND the median pairwise Spearman correlation of the district field means over the 5 refits (80% of training events) is
  at least 0.8 in that country. No event cutoff; a country with no test event is "not judged".
* Placebo (deciding): K3-tech, the same model fitted on technological events, scored on the same flood test events like K3. If it clears the pooled rule, K3 is adopted nowhere; if it
  clears the per-country rule in a country, K3 is not adopted there. The geophysical placebo (K3-geo) is reported pooled only.
* Also reported (not deciding): K1 (river term, held out: fitted on 2000-2012), and the 5-fold split by event (fixed seed, same folds for all keys).
Usage: ``pixi run python -I experiments/spatial_hazard/district_field_eval.py``. Output: results/2026-12-10-gp-district-field/part1_*.csv
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr

sys.path.insert(0, "experiments/spatial_hazard")
import district_field_k3 as k3
import space_time as st

from climate_risk.config.registry import load_place, resolve_isos

RES = k3.RESULTS
ISOS = tuple(resolve_isos(load_place("sea")))


def read(run: str) -> pd.DataFrame | None:
    f = RES / f"{run}_field.csv"
    return pd.read_csv(f) if f.exists() else None


def score_rows(rows, iso_arr, weights) -> np.ndarray:
    out = []
    for country, union, count in rows:
        inc = iso_arr == country
        tot, part = weights[inc].sum(), weights[union].sum()
        out += [np.log(part / tot) if part > 0 and tot > 0 else np.nan] * count
    return np.array(out)


def gain_table(name, rows, iso_arr, key_w, k0_w) -> pd.DataFrame:
    res = []
    for scope in ("ALL", *ISOS):
        r = [x for x in rows if scope == "ALL" or x[0] == scope]
        if not r:
            res.append(dict(key=name, scope=scope, events=0, gain=np.nan, se=np.nan, ratio=np.nan, clears=False, judged=False))
            continue
        d = score_rows(r, iso_arr, key_w) - score_rows(r, iso_arr, k0_w)
        d = d[np.isfinite(d)]
        mean, se = (d.mean(), d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else (np.nan, np.nan)
        res.append(dict(key=name, scope=scope, events=len(d), gain=mean, se=se, ratio=mean / se if se and se > 0 else np.nan, clears=bool(len(d) > 1 and mean > 2 * se), judged=len(d) > 0))
    return pd.DataFrame(res)


def main() -> None:
    geo = st.build_geography(ISOS)
    saved = pd.read_parquet(k3.FOOT / "sea_atoms_pop.parquet")
    iso_arr = saved["iso"].to_numpy()
    k0 = saved["pop2005"].to_numpy().astype(float)
    test = k3.build_record(geo, k3.EVENT_SET["K3"], 2013, 2018)
    rows = [(iso_arr[np.asarray(u)[0]], np.asarray(u), int(test["multiplicity"][i])) for i, (lvl, _, u) in enumerate(test["keys"]) if lvl != "ADM0" for u in [test["unions"][i]]]
    print("test events naming districts or provinces:", sum(r[2] for r in rows), flush=True)
    tables = []
    keys = {}
    for run, label in (("K3", "K3"), ("TECH", "K3-tech"), ("GEO", "K3-geo"), ("K3_d2000", "K3-d2000"), ("TECH_d2000", "K3-tech-d2000")):
        d = read(run)
        if d is not None:
            keys[label] = d["share_mean"].to_numpy()
    d = read("K1")
    if d is not None:
        keys["K1"] = k0 * np.exp(float(d["river_slope_mean"].iloc[0]) * saved["river_z"].to_numpy())
    for label, w in keys.items():
        tables.append(gain_table(label, rows, iso_arr, w, k0))
    out = pd.concat(tables) if tables else pd.DataFrame()
    # stability of K3 over its 5 refits
    stab = []
    subs = [read(f"K3_sub{s}") for s in range(1, 6)]
    if all(s is not None for s in subs):
        for iso in ISOS:
            m = iso_arr == iso
            rho = [spearmanr(subs[i]["field_mean"][m], subs[j]["field_mean"][m])[0] for i in range(5) for j in range(i + 1, 5)]
            stab.append(dict(scope=iso, median_spearman=float(np.nanmedian(rho)), min_spearman=float(np.nanmin(rho))))
    stab = pd.DataFrame(stab)
    out.to_csv(RES / "part1_gain.csv", index=False)
    stab.to_csv(RES / "part1_stability.csv", index=False)
    # decision
    verdict = []
    if "K3" in keys and not out.empty:
        t = out[out.key == "K3"].set_index("scope")
        tech = out[out.key == "K3-tech"].set_index("scope") if "K3-tech" in keys else None
        st_ = stab.set_index("scope") if len(stab) else None
        pooled = bool(t.loc["ALL", "clears"])
        tech_pooled = bool(tech.loc["ALL", "clears"]) if tech is not None else None
        for iso in ISOS:
            judged = bool(t.loc[iso, "judged"])
            ok_gain = bool(t.loc[iso, "clears"])
            ok_stab = None if st_ is None else bool(st_.loc[iso, "median_spearman"] >= 0.8)
            ok_tech = None if tech is None else (not bool(tech.loc[iso, "clears"]))
            adopt = judged and pooled and ok_gain and bool(ok_stab) and bool(ok_tech) and (tech_pooled is False)
            verdict.append(dict(country=iso, test_events=int(t.loc[iso, "events"]), judged=judged, gain=t.loc[iso, "gain"], se=t.loc[iso, "se"], clears_own_rule=ok_gain, pooled_clears=pooled,
                                stability_ok=ok_stab, tech_placebo_clean=ok_tech, tech_pooled_clears=tech_pooled, adopted=adopt))
    pd.DataFrame(verdict).to_csv(RES / "part1_verdict.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(out.to_string(index=False))
        print(stab.to_string(index=False))
        print(pd.DataFrame(verdict).to_string(index=False))


if __name__ == "__main__":
    main()
