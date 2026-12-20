"""Task 10c: Part 1 adoption rule with the cleaner placebo K3-dry (technological events without water transport and marine spills). K3 = the existing main fit (not refitted).
Adopted in a country only if K3 clears its own rule (gain > 2 SE), stability >= 0.8, and K3-dry does not clear the rule in that country; if K3-dry clears the pooled rule, K3 is adopted nowhere.
Reported beside: K3-tech (original placebo), K3-dry-d2000 (2000+2000 convergence rerun, if present). Usage: pixi run python -I experiments/spatial_hazard/district_field_eval_dry.py"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments/spatial_hazard")
import district_field_eval as ev
import district_field_k3 as k3
import space_time as st

RES, ISOS = ev.RES, ev.ISOS


def main() -> None:
    geo = st.build_geography(ISOS)
    saved = pd.read_parquet(k3.FOOT / "sea_atoms_pop.parquet")
    iso_arr, k0 = saved["iso"].to_numpy(), saved["pop2005"].to_numpy().astype(float)
    test = k3.build_record(geo, k3.EVENT_SET["K3"], 2013, 2018)
    rows = [(iso_arr[np.asarray(u)[0]], np.asarray(u), int(test["multiplicity"][i])) for i, (lvl, _, u) in enumerate(test["keys"]) if lvl != "ADM0" for u in [test["unions"][i]]]
    tabs = {}
    for run, label in (("K3", "K3"), ("TECH", "K3-tech"), ("DRY", "K3-dry"), ("DRY_d2000", "K3-dry-d2000")):
        d = ev.read(run)
        if d is not None:
            tabs[label] = ev.gain_table(label, rows, iso_arr, d["share_mean"].to_numpy(), k0).set_index("scope")
    stab = pd.read_csv(RES / "part1_stability.csv").set_index("scope")
    out = []
    for iso in ("ALL", *ISOS):
        r = dict(scope=iso)
        for lab, t in tabs.items():
            r |= {f"{lab}_gain": t.loc[iso, "gain"], f"{lab}_se": t.loc[iso, "se"], f"{lab}_clears": bool(t.loc[iso, "clears"])}
        out.append(r)
    out = pd.DataFrame(out)
    out.to_csv(RES / "part1c_gain.csv", index=False)
    verdict = []
    for lab in [x for x in ("K3-dry", "K3-dry-d2000") if x in tabs]:
        pooled_dry = bool(tabs[lab].loc["ALL", "clears"])
        for iso in ISOS:
            t3, td = tabs["K3"].loc[iso], tabs[lab].loc[iso]
            adopt = bool(t3["judged"]) and bool(t3["clears"]) and bool(stab.loc[iso, "median_spearman"] >= 0.8) and not bool(td["clears"]) and not pooled_dry
            verdict.append(dict(placebo=lab, country=iso, k3_clears=bool(t3["clears"]), stability_ok=bool(stab.loc[iso, "median_spearman"] >= 0.8), dry_clears_country=bool(td["clears"]), dry_clears_pooled=pooled_dry, adopted=adopt))
    verdict = pd.DataFrame(verdict)
    verdict.to_csv(RES / "part1c_verdict.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        print(out.to_string(index=False))
        print(verdict.to_string(index=False))


if __name__ == "__main__":
    main()
