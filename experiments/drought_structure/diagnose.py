"""
Task 13c, step 2: where does the too-small loss in severe droughts come from? Refits chosen simulated sets with a chosen structure, keeps the
draws, and scores the drought part in groups of rows chosen in different ways: by the true effect (unknown in practice), by the estimated
effect, by the recorded loss together with a dry season (the rule of step 4), and by the hazard alone. Also swaps in the true multipliers or
the true curve, one at a time.

Usage: ``pixi run python -I experiments/drought_structure/diagnose.py <v3|v4|v5|v6|v7|v7n> <set> ...``  (v7 is joint_model.py; v5-v7 are one model written in three ways; v7n: non-centred multipliers; finished fits are skipped)
Output: results/2026-12-13-drought-structure/diagnose/<structure>_XX.npz and groups printed to the log
"""

import importlib.util
import sys
import time

from pathlib import Path

import numpy as np


def module(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(mod)
    return mod


HERE = Path(__file__).resolve().parent
sim = module("simulate", HERE / "simulate.py")
STORE = sim.RESULTS / "diagnose"


def score(p: dict, jm, i: int, data: dict) -> None:
    rng = np.random.default_rng(1300 + i)
    t = sim.truth(i, rng)
    y, g, mult = sim.make(t, data, rng)
    thin = {k: (v[:: len(v) // 1000] if v.ndim and len(v) >= 1000 else v) for k, v in p.items()}
    x, idx, cov = data["x"], data["idx"], data["cov"]
    fit = np.zeros((1000, len(idx)), np.float32)
    for lo in range(0, len(idx), 1000):
        r = slice(lo, lo + 1000)
        fit[:, r] = jm.effects(thin, x[r], idx[r], cov)[0].sum(-1)
    true, med, loss = g.sum(1), np.median(fit, 0), y.sum(1)
    swap_m = {**thin, **{f"mult_{k}": np.repeat(mult[None, :, j], 1000, 0) for j, k in enumerate(jm.KINDS)}}
    dry = np.maximum(0, -x[:, 0, 2])
    long = sum((thin[f"long_{k}"][:, :1] + thin[f"long_{k}"][:, 1:] * cov[idx, 1][None]) * dry for k in jm.KINDS)
    curve = sum(thin[f"mult_{k}"][:, idx] * sim.curve(x[:, 0, j], t["curves"][j]) for j, k in enumerate(jm.KINDS)) + long
    groups = {
        "true effect < -0.2": true < -0.2,
        "estimated effect < -0.2": med < -0.2,
        "recorded < -0.2 and season < -1.5": (loss < -0.2) & (x[:, 0, 1] < -1.5),
        "season < -1.5": x[:, 0, 1] < -1.5,
        "season < -2": x[:, 0, 1] < -2,
        "season or sowing < -2.5": (x[:, 0, :2] < -2.5).any(1),
    }
    lo_r, hi_r = np.quantile(fit, [0.055, 0.945], axis=0)
    print(f"  {'rows chosen by':36s} {'n':>4s} {'true':>7s} {'median':>7s} {'89% interval':>17s} {'ratio':>6s} | {'true mult':>9s} {'true curve':>10s} | rows inside")
    for name, s in groups.items():
        if s.sum() < 5:
            continue
        m = fit[:, s].mean(1)
        lo, mid, hi = np.quantile(m, [0.055, 0.5, 0.945])
        a = np.median(jm.effects(swap_m, x[s], idx[s], cov)[0].sum(-1).mean(1))
        b = np.median(curve[:, s].mean(1))
        tr = true[s].mean()
        inside = ((lo_r <= true) & (true <= hi_r))[s].mean()
        print(f"  {name:36s} {s.sum():4d} {tr:7.3f} {mid:7.3f} [{lo:7.3f},{hi:7.3f}] {mid / tr:6.3f} | {a / tr:9.3f} {b / tr:10.3f} | {inside:.2f}")
    for j, k in enumerate(jm.KINDS):
        q = np.quantile(jm.response(thin, k, sim.GRID[:4]), [0.055, 0.5, 0.945], axis=0)
        print(f"  f_{k} at -3, -2.5, -2, -1.5: true", sim.curve(sim.GRID[:4], t["curves"][j]).round(3), "median", q[1].round(3), "low", q[0].round(3), "high", q[2].round(3))


def main() -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    name = sys.argv[1]
    jm = module("jm", sim.RESULTS / f"joint_model_{name}.py.txt") if name in ("v3", "v4", "v5", "v6") else sim.jm
    kw = {"centred": (False, False)} if name == "v7n" else {}
    data = jm.load()
    for i in map(int, sys.argv[2:]):
        path = STORE / f"{name}_{i:02d}.npz"
        if sim.PAUSE.exists():
            return
        if not path.exists():
            rng = np.random.default_rng(1300 + i)
            y = sim.make(sim.truth(i, rng), data, rng)[0]
            start = time.time()
            p = jm.sample(data, y, seed=i + 1, keep=4000, **kw)
            np.savez(path, **p, seconds=time.time() - start)
        p = dict(np.load(path))
        curves = np.column_stack([jm.response(p, k, sim.GRID) for k in jm.KINDS])
        rhat, ess = jm.convergence(curves)
        chains = p.get("div_chain", "")
        print(f"{name} set {i}: r-hat {p['rhat']:.3f} ({p['worst']}), ess {p['ess']:.0f}; curves {rhat.max():.3f}, {ess.min():.0f}; divergences {p['divergences']} {chains}, steps {p.get('steps', '')}, {p['seconds']:.0f} s", flush=True)
        score(p, jm, i, data)


if __name__ == "__main__":
    main()
