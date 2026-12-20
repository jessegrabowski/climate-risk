"""
Task 13c, step 2: measured geometry of the posterior of one simulated set. Short pilot run, curvature (minus the Hessian of the log posterior,
by finite differences of the gradient) averaged over pilot draws, its eigenvalues after scaling each parameter, the worst directions, and a
test run of NUTS with that full matrix as its metric.

Usage: ``pixi run python -I experiments/drought_structure/geometry.py <set>``
"""

import importlib.util
import sys
import time

from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("simulate", Path(__file__).resolve().parent / "simulate.py")
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)  # type: ignore[union-attr]
jm = sim.jm


def main() -> None:
    i = int(sys.argv[1])
    data = jm.load()
    rng = np.random.default_rng(1300 + i)
    y = sim.make(sim.truth(i, rng), data, rng)[0]
    model = jm.build(data, y)
    start = time.time()
    points, _ = jm.pilot(model, seed=i + 1)
    print(f"pilot {time.time() - start:.0f} s, {len(points)} points", flush=True)
    start = time.time()
    h, names = jm.curvature(model, points)
    print(f"curvature of {len(h)} parameters {time.time() - start:.0f} s", flush=True)
    d = 1 / np.sqrt(np.abs(np.diag(h)))
    e, v = np.linalg.eigh(h * d[:, None] * d[None])
    print("eigenvalues after scaling: smallest", e[:8].round(4), "largest", e[-5:].round(1), "below zero", (e < 0).sum())
    for j in (0, 1, 2, -1, -2):
        top = np.argsort(-np.abs(v[:, j]))[:6]
        print(f"  {e[j]:.4f}:", ", ".join(f"{names[t]} {v[t, j]:.2f}" for t in top))
    start = time.time()
    p = jm.sample(data, y, seed=i + 1, keep=4000)
    curves = np.column_stack([jm.response(p, k, sim.GRID) for k in jm.KINDS])
    rhat, ess = jm.convergence(curves)
    print(
        f"full metric, set {i}: r-hat {p['rhat']:.3f} ({p['worst']}), ess {p['ess']:.0f}; curves {rhat.max():.3f}, {ess.min():.0f}; "
        f"divergences {p['divergences']}, steps {p['steps']}, {time.time() - start:.0f} s"
    )


if __name__ == "__main__":
    main()
