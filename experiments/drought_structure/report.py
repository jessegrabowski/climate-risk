"""
Step 2 report over the v8 sets (definitions fixed on 15 Dec before the 16 new sets finished).
Converged: r-hat <= 1.01 and bulk ESS >= 400 for every curve point and drought total, and for every shared parameter.
Two readings: a country-year with recorded production fall worse than -0.5 ln in which the drought part explains more than 75% of the fall
with at least 5.5% probability and less than 25% with at least 5.5% probability.
Usage: report.py [store]   (default sim_v8)
"""

import importlib.util
import json
import sys

from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("simulate", Path(__file__).resolve().parent / "simulate.py")
sim = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sim)
jm = sim.jm
store = sim.RESULTS / (sys.argv[1] if len(sys.argv) > 1 else "sim_v8")
data = jm.load()
iso, year = data["iso"][data["idx"]], data["rows"]["year"].to_numpy()
SEL = ("record_worst20", "severe_by_record", "severe_by_truth")
lines, keep = [], []
for f in sorted(store.glob("set_*.json")):
    s, i = json.loads(f.read_text()), int(f.stem[4:])
    worst_total = max(v[0] for v in s["totals"].values())
    low_ess = min(v[1] for v in s["totals"].values())
    ok = s["rhat"] <= 1.01 and s["ess"] >= 400 and worst_total <= 1.01 and low_ess >= 400
    rng = np.random.default_rng(1300 + i)
    t = sim.truth(i, rng)
    y, g, _ = sim.make(t, data, rng)
    p = dict(np.load(store / f"draws_{i:02d}.npz"))
    p = {k: (v[::4] if v.ndim and len(v) == 4000 else v) for k, v in p.items()}
    fall = y.sum(1)
    r = np.flatnonzero(fall < -0.5)
    e = jm.effects(p, data["x"][r], data["idx"][r], data["cov"])[0].sum(-1) / fall[r]
    both = r[((e > 0.75).mean(0) >= 0.055) & ((e < 0.25).mean(0) >= 0.055)]
    rows = {n: next((x for x in s["rows"] if x["name"] == n), None) for n in SEL}
    keep.append({"set": i, "kind": t["kind"], "ok": ok, "rows": rows, "both": len(both), "falls": len(r)})
    lines.append(
        f"{i:2d} {t['kind']:8s} {'pass' if ok else 'FAIL'} r-hat shared {s['rhat']:.3f} ({s['worst']}), totals {worst_total:.3f}, ESS {min(s['ess'], low_ess):.0f}, "
        f"div {s['divergences']} | two readings {len(both)} of {len(r)} falls below -0.5: {', '.join(f'{iso[j]} {year[j]}' for j in both[:6])}"
    )
    for n, x in rows.items():
        if x:
            lines.append(f"      {n:17s} true {x['true']:7.3f} est {x['median']:7.3f} [{x['lo']:7.3f}, {x['hi']:7.3f}] {'in' if x['inside'] else 'OUT'}")
print("\n".join(lines))
good = [k for k in keep if k["ok"]]
print(f"\nconverged {len(good)} of {len(keep)}; failed: {[(k['set'], k['kind']) for k in keep if not k['ok']]}")
for n in SEL:
    v = [k["rows"][n] for k in good if k["rows"][n] and k["kind"] != "none"]
    if v:
        err = np.array([x["median"] - x["true"] for x in v])
        rel = np.array([x["median"] / x["true"] for x in v])
        small = int((err > 0).sum())
        from scipy.stats import binomtest

        print(
            f"{n:17s} sets {len(v)}: interval holds truth {np.mean([x['inside'] for x in v]):.2f}; loss too small in {small} of {len(v)} "
            f"(sign test p {binomtest(small, len(v)).pvalue:.3f}); mean error {err.mean():+.3f}, median estimate / true {np.median(rel):.2f}; "
            f"truth beyond the interval on the large-loss side {sum(x['true'] < x['lo'] for x in v)}, on the other side {sum(x['true'] > x['hi'] for x in v)}"
        )
print("sets with at least one two-reading fall:", sum(k["both"] > 0 for k in keep), "of", len(keep), "| total such falls", sum(k["both"] for k in keep))
