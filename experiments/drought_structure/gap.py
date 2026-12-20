"""Step 2 check: which countries make the losses too small? Per selection, the gap by country, and with the main country left out."""
import importlib.util, sys
from pathlib import Path
import numpy as np

s = importlib.util.spec_from_file_location("sim", Path("experiments/drought_structure/simulate.py").resolve())
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
jm, i, store = m.jm, int(sys.argv[1]), sys.argv[2]
d = jm.load("crop")
rng = np.random.default_rng(1300 + i)
t = m.truth(i, rng)
y, g, mu = m.make(t, d, rng)
p = dict(np.load(m.RESULTS / store / f"draws_{i:02d}.npz"))
p = {k: (v[::4] if v.ndim and len(v) == 4000 else v) for k, v in p.items()}
iso, yr, prod, loss, season = d["iso"][d["idx"]], d["rows"]["year"].to_numpy(), g.sum(1), y.sum(1), d["x"][:, 0, 1]
every = np.hstack([jm.effects(p, d["x"][a : a + 1000], d["idx"][a : a + 1000], d["cov"])[0].sum(-1) for a in range(0, len(prod), 1000)])
dry = np.flatnonzero(season < -1.5)
picks = {
    "20 worst recorded": dry[np.argsort(loss[dry])[:20]],
    "severe by record": np.flatnonzero((loss < -0.2) & (season < -1.5)),
    "severe by true effect": np.flatnonzero(prod < -0.2),
    "season below -2": np.flatnonzero(season < -2),
}
for lab, r in picks.items():
    v = every[:, r].mean(1)
    gap = (np.median(every[:, r], 0) - prod[r]) / len(r)
    by = sorted(((gap[iso[r] == c].sum(), c, int((iso[r] == c).sum())) for c in set(iso[r])), key=lambda q: -abs(q[0]))
    print(f"{lab} ({len(r)} rows): true {prod[r].mean():.3f} estimated {np.median(v):.3f} [{np.quantile(v, 0.055):.3f}, {np.quantile(v, 0.945):.3f}]; largest parts of the gap:", [(c, n, round(float(a), 3)) for a, c, n in by[:4]])
    for drop in (1, 2):
        k = r[~np.isin(iso[r], [c for _, c, _ in by[:drop]])]
        w = every[:, k].mean(1)
        print(f"    without {', '.join(c for _, c, _ in by[:drop])}: true {prod[k].mean():.3f} estimated {np.median(w):.3f} [{np.quantile(w, 0.055):.3f}, {np.quantile(w, 0.945):.3f}]")
print("row by row, 20 worst recorded: country, year, recorded, true, estimate, 5.5%, 94.5%")
for j in picks["20 worst recorded"]:
    q = np.quantile(every[:, j], [0.5, 0.055, 0.945])
    print(f"   {iso[j]} {yr[j]}  {loss[j]:6.2f} {prod[j]:6.2f}  {q[0]:6.2f} [{q[1]:.2f}, {q[2]:.2f}]")
