"""
v9 simulated sets: how the spread, nu_m and the country effects are recovered (coordinator, 16 Dec: does v9 protect the typical country
from the strong responders?). Per set and outcome: the spread m_sd and nu_m against their truth (prior of nu_m: nu_m - 1 ~ Gamma(2, 0.1),
10/50/90% at 6.3 / 17.8 / 39.9), and the country effect at SPEI -2 (multiplier x curve, the identified product) for the strong
responders (true country effect beyond 2 spreads, |z| > 2) and the typical countries (|z| < 1): 89% coverage and error in ln.
Also the curve roughness (bend) per chain: how often it sits at its floor and whether the chains split (coordinator, 16 Dec).
Usage: ``pixi run python -I experiments/drought_structure/recovery_heavy.py [store]`` (default sim_v8_heavy); finished sets only.
"""

import importlib.util
import json
import os
import sys

from pathlib import Path

import numpy as np

os.environ.setdefault("DROUGHT_SAMPLER", "heavy")  # v10: DROUGHT_SAMPLER=shared with store sim_v8_shared
_spec = importlib.util.spec_from_file_location("sim", Path(__file__).resolve().parent / "simulate.py")
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)  # type: ignore[union-attr]
jm = sim.jm
R = Path(__file__).resolve().parents[2] / "results" / "2026-12-13-drought-structure"


def interval(x: np.ndarray) -> tuple[float, float, float]:
    lo, med, hi = np.quantile(x, [0.055, 0.5, 0.945])
    return float(lo), float(med), float(hi)


def main(store: str) -> None:
    d = jm.load()
    pooled: dict = {}
    print(f"store {store}; effect = country effect at SPEI -2 (ln); cover = share inside the 89% interval; err = estimate (median) - truth")
    for i in range(20):
        f = R / store / f"draws_{i:02d}.npz"  # v10 sets store the shared multiplier as mult (and as mult_area, mult_yield)
        if not f.exists():
            continue
        p = dict(np.load(f))
        rng = np.random.default_rng(1300 + i)
        t = sim.truth(i, rng)
        _, _, mult = sim.make(t, d, rng)  # also scales the true curves, as in simulate.run
        heavy = t["nu_m"] is not None
        for k, o in enumerate(jm.KINDS):
            z = (np.log(mult[:, k]) - d["cov"] @ np.array(t["beta"][k])) / t["m_sd"][k]
            true_eff = mult[:, k] * sim.curve(np.array([-2.0]), t["curves"][k])[0]
            est = p[f"mult_{o}"] * jm.response(p, o, np.array([-2.0]))[:, :1]  # draws x countries
            lo, med, hi = np.quantile(est, [0.055, 0.5, 0.945], axis=0)
            inside, err = (lo <= true_eff) & (true_eff <= hi), med - true_eff
            sd_i, nu_i = interval(p[f"m_sd_{o}"]), interval(p[f"nu_m_{o}"])
            b = np.median(p[f"bend_{o}"].reshape(4, -1), axis=1)  # per chain
            floor, split = bool(np.median(b) < 0.003), bool(b.max() / b.min() > 3)  # 0.003: 3.8 prior SD below the prior centre 0.03
            pooled.setdefault(("heavy" if heavy else "normal", o, "bend"), []).append((floor, split))
            line = (
                f"set {i:2d} {o:5s} {'heavy' if heavy else 'normal'} ({t['kind']}): m_sd true {t['m_sd'][k]:.2f}, est {sd_i[1]:.2f} "
                f"[{sd_i[0]:.2f}, {sd_i[2]:.2f}]; nu_m true {t['nu_m'][k] if heavy else float('inf'):.1f}, est {nu_i[1]:.1f} "
                f"[{nu_i[0]:.1f}, {nu_i[2]:.1f}]; bend per chain {[round(float(v), 3) for v in b]}{' FLOOR' if floor else ''}{' SPLIT' if split else ''}"
            )
            for name, sel in (("strong", np.abs(z) > 2), ("typical", np.abs(z) < 1)):
                if sel.any():
                    line += (f"; {name} n {sel.sum()}: cover {inside[sel].mean():.2f}, err mean {err[sel].mean():+.3f}, "
                             f"median |err| {np.median(np.abs(err[sel])):.3f}")
                key = ("heavy" if heavy else "normal", o, name)
                pooled.setdefault(key, []).append((inside[sel], err[sel], np.abs(true_eff[sel])))
            key = ("heavy" if heavy else "normal", o, "m_sd")
            pooled.setdefault(key, []).append((sd_i[0] <= t["m_sd"][k] <= sd_i[2], sd_i[1] / t["m_sd"][k]))
            print(line)
        mix = []  # 17 Dec (coordinator): spread mixing per set and outcome, from the saved draws (chain order)
        for o in jm.KINDS:
            r_, e_ = jm.convergence(np.log(p[f"m_sd_{o}"])[:, None])
            mix.append(f"{o} m_sd r-hat {float(r_[0]):.3f} ESS {float(e_[0]):.0f}")
            pooled.setdefault(("mix", o, "m_sd"), []).append((i, t["kind"], float(r_[0]), float(e_[0])))
        if "r_m" in p:
            r_, e_ = jm.convergence(p["r_m"][:, None])
            mix.append(f"r_m r-hat {float(r_[0]):.3f} ESS {float(e_[0]):.0f}")
        print(f"   set {i} ({t['kind']}) spread mixing: " + "; ".join(mix))
        if "r_m" in p:  # v11: correlation of the area and yield multipliers (true 0 in the v9b truth, 1 in the v10 truth)
            r_i = interval(p["r_m"])
            print(f"   r_m est {r_i[1]:.2f} [{r_i[0]:.2f}, {r_i[2]:.2f}], true {1.0 if sim.SHARED else 0.0:.0f}; "
                  f"sample corr of the true ln multipliers {np.corrcoef(np.log(mult[:, 0]), np.log(mult[:, 1]))[0, 1]:.2f}")
        js = R / store / f"set_{i:02d}.json"
        if js.exists():  # 17 Dec: severe-year losses (simulate.run rows), est / true and inside the 89% interval
            rows = {r["name"]: r for r in json.loads(js.read_text())["rows"]}
            for name in ("severe_by_truth", "severe_by_record", "mean_effect_severe"):
                if name in rows and rows[name]["true"] != 0:
                    r = rows[name]
                    pooled.setdefault(("all", "prod", name), []).append((r["median"] / r["true"], r["inside"]))
        if sim.SEPARATE and "mult" in p:  # misspecification check: v10's one multiplier against the separate true area and yield ones
            da, dy = [
                np.log(mult[:, k]) - np.median(np.log(mult[:, k])) for k in (0, 1)]
            est = np.median(np.log(p["mult"]), axis=0)
            de = est - np.median(est)
            wa, wy = np.linalg.lstsq(np.column_stack([da, dy]), de, rcond=None)[0]
            far = np.abs(dy - da) > 0.5
            pos = (de[far] - da[far]) / (dy[far] - da[far])
            print(f"   shared multiplier (deviation from the median country) ~ {wa:.2f} x true area + {wy:.2f} x true yield; corr with area "
                  f"{np.corrcoef(de, da)[0, 1]:.2f}, with yield {np.corrcoef(de, dy)[0, 1]:.2f}, true area-yield corr {np.corrcoef(da, dy)[0, 1]:.2f}; "
                  f"where area and yield differ by more than 0.5 (n {far.sum()}): position 0 = area, 1 = yield, median {np.median(pos):.2f} "
                  f"[25-75%: {np.quantile(pos, 0.25):.2f} to {np.quantile(pos, 0.75):.2f}]")
    print("pooled over the finished sets:")
    for (h, o, name), v in sorted(pooled.items()):
        if h == "mix":
            print(f"  {o:5s} m_sd ESS by set: " + ", ".join(f"{i} ({k}) {e:.0f}" for i, k, _, e in sorted(v))
                  + f"; below 400 in {sum(e < 400 for *_, e in v)} of {len(v)}, r-hat above 1.01 in {sum(r > 1.01 for _, _, r, _ in v)}")
        elif h == "all":
            print(f"  {name}: est / true median {np.median([a for a, _ in v]):.2f} (range {min(a for a, _ in v):.2f} to "
                  f"{max(a for a, _ in v):.2f}), inside the 89% interval {np.mean([b for _, b in v]):.2f} of {len(v)} sets")
        elif name == "bend":
            print(f"  {h:6s} {o:5s} bend at its floor (median < 0.003) in {sum(a for a, _ in v)} of {len(v)} sets; chains split "
                  f"(chain medians differ more than 3 times) in {sum(c for _, c in v)}, of which at the floor "
                  f"{sum(a and c for a, c in v)}")
        elif name == "m_sd":
            print(f"  {h:6s} {o:5s} m_sd: inside {np.mean([a for a, _ in v]):.2f} of {len(v)} sets, est / true median "
                  f"{np.median([b for _, b in v]):.2f} (range {min(b for _, b in v):.2f} to {max(b for _, b in v):.2f})")
        else:
            ins, err, size = (np.concatenate([x[j] for x in v]) for j in range(3))
            if len(ins):
                print(f"  {h:6s} {o:5s} {name:7s} countries {len(ins):4d}: cover {ins.mean():.2f} (0.89 expected), err mean "
                      f"{err.mean():+.3f}, median |err| {np.median(np.abs(err)):.3f}, median |true effect| {np.median(size):.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim_v8_heavy")
