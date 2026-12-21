"""
Task 13c, step 2: can the joint model find what is put in? Twenty simulated panels with known parameters, on the real panel's rows, hazards,
aridity and irrigation; only area and yield are simulated.

True response f(x) = lin * x - drop * [logistic((thr - x) / width) - logistic(thr / width)] - wet * max(0, x - 1) - 4 quad * (max(0, -x) / 2)^power: a straight line plus a
crop-failure step of depth ``drop`` (ln) below ``thr``. The sets span: no drought effect at all (sets 0-1); smooth responses (power 1.5 to 3; the trend of the model has power 1 and 2); a sharp yield
failure threshold (width 0.05-0.15); and an area collapse (drop 0.3-0.7 ln, as Morocco 2024 in FAOSTAT and sown area in 2022).
Saved per set: posterior median and 89% interval against the truth for the curves, every shared parameter, the area share of the dry-year
loss, and the size of the drought part in rows where the true production effect is worse than -0.2 ln.

Usage: ``pixi run python -I experiments/drought_structure/simulate.py [first last]``  (finished sets are skipped; stops on the pause flag)
Output: results/2026-12-13-drought-structure/sim<TAG>/set_XX.json, sim<TAG>.csv
"""

import importlib.util
import json
import logging
import os
import sys
import time

from pathlib import Path

import numpy as np
import polars as pl

SAMPLER = os.environ.get("DROUGHT_SAMPLER", "")  # "spread": the sampler with the joint spread move (joint_model_spread.py)
_spec = importlib.util.spec_from_file_location("joint_model", Path(__file__).resolve().parent / f"joint_model{'_' + SAMPLER if SAMPLER else ''}.py")
jm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jm)  # type: ignore[union-attr]

RESULTS = Path("results/2026-12-13-drought-structure")
PAUSE = Path("/home/jan/work/coord/pause-drought")
TAG = "_v8" + (f"_{SAMPLER}" if SAMPLER else "") + {"separate": "_separate", "shared": "_sharedtruth", "reallike": "_reallike"}.get(os.environ.get("DROUGHT_TRUTH", ""), "")
HEAVY = SAMPLER in ("heavy", "shared", "corr", "corr2", "corr3")  # v11 (joint_model_corr.py, 17 Dec) reads the v9b truth by default, DROUGHT_TRUTH=shared the v10 truth  # v9 model (joint_model_heavy.py): odd sets get heavy-tailed true multipliers
# v10 (joint_model_shared.py): one true multiplier per country for both outcomes, area's draw (see make). DROUGHT_TRUTH=separate keeps the
# v9b truth (one multiplier per outcome) for the misspecification check (coordinator, 16 Dec); output sim_v8_shared_separate/
SEPARATE = os.environ.get("DROUGHT_TRUTH", "") == "separate"
SHARED = (SAMPLER == "shared" and not SEPARATE) or os.environ.get("DROUGHT_TRUTH", "") == "shared"
REAL = os.environ.get("DROUGHT_TRUTH", "") == "reallike"  # 20 Dec (v11c): sets like the real data, see ``real_like``
DRAWS = int(os.environ.get("DROUGHT_DRAWS", "0"))  # 16 Dec: 1,500 draws per chain for the v10 sets; 0 = the model's default
GRID = np.array([-3.0, -2.5, -2.0, -1.5, -1.0, 1.0, 2.0])
_log = logging.getLogger("simulate")


def logistic(v: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(v, -500, 500)))


def curve(x: np.ndarray, t: dict) -> np.ndarray:
    step = logistic((t["thr"] - x) / t["width"]) - logistic(t["thr"] / t["width"])
    return t["lin"] * x - t["drop"] * step - t["wet"] * np.maximum(0, x - 1) - 4 * t["quad"] * (np.maximum(0, -x) / 2) ** t["power"]


def truth(i: int, rng: np.random.Generator) -> dict:
    """Parameter set i. The kind cycles so that each named case appears several times."""
    kind = "none" if i < 2 else ["smooth", "sharp", "collapse"][(i - 2) % 3]
    t: dict = {"kind": kind, "curves": []}
    power = np.random.default_rng(9000 + i).uniform(1.5, 3, 2)  # own stream: the other parameters stay as in earlier batches
    for k in range(2):  # area, yield
        c = {
            "lin": 0.0 if kind == "none" else rng.uniform(0.005, 0.04),
            "drop": 0.0,
            "thr": rng.uniform(-2.0, -1.2),
            "width": rng.uniform(0.2, 0.5),
            "wet": 0.0 if kind == "none" else rng.uniform(0, 0.04),
        }
        c["quad"], c["power"] = 0.0, float(power[k])
        if kind == "smooth":
            c["quad"] = rng.uniform(0.01, 0.06)
        elif kind == "sharp":
            c["drop"] = rng.uniform(0.2, 0.6) if k == 1 else rng.uniform(0, 0.1)
            c["width"] = rng.uniform(0.05, 0.15)
        elif kind == "collapse":
            c["drop"] = rng.uniform(0.3, 0.7) if k == 0 else rng.uniform(0.1, 0.4)
            c["width"] = rng.uniform(0.05, 0.3)
        t["curves"].append(c)
    on = 0.0 if kind == "none" else 1.0
    t |= {
        "nu": float(rng.uniform(1.8, 8)),
        "rho": float(rng.uniform(-0.1, 0.5)),
        "kappa": float(rng.uniform(0, 1)),  # replaced below; drawn here so that the other parameters stay as in earlier batches
        "beta": (rng.normal(0, 0.3, (2, 2))).tolist(),
        "m_sd": rng.uniform(0.2, 0.8, 2).tolist(),
        "long": (on * rng.normal(0, 0.02, (2, 2))).tolist(),
        "a_sd": 0.03, "tau": rng.uniform(0.005, 0.03, 2).tolist(),
        "s_m": [float(np.log(rng.uniform(0.03, 0.07))), float(np.log(rng.uniform(0.07, 0.12)))],
        "s_sd": rng.uniform(0.4, 0.8, 2).tolist(),
    }  # fmt: skip
    wide = np.random.default_rng(7000 + i)  # v8: ranges widened after the first real fits (yield m_sd near 1.4, kappa near 1.15)
    t |= {"kappa": float(wide.normal(1, 0.25)), "m_sd": wide.uniform(0.3, 1.8, 2).tolist(), "beta": wide.normal(0, 0.5, (2, 2)).tolist()}
    # v9 (heavy-tailed multipliers): in odd sets the country effects on ln m are Student-t with nu_m from 2 to 5 (own stream); even sets keep
    # the Normal truth and are the v8 sets unchanged, so the v9 model is also checked where its extra freedom is not needed
    t["nu_m"] = np.random.default_rng(11000 + i).uniform(2, 5, 2).tolist() if HEAVY and i % 2 else None
    if SHARED:  # v10: area's beta, spread and tail for both outcomes; every random draw stays as in the v9 sets
        t["beta"][1], t["m_sd"][1] = list(t["beta"][0]), t["m_sd"][0]
        if t["nu_m"] is not None:
            t["nu_m"][1] = t["nu_m"][0]
    return t


def make(t: dict, data: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulated outcomes, the true drought part g (rows, outcome) and the true multipliers (country, outcome)."""
    x, idx, cov, nc = data["x"], data["idx"], data["cov"], len(data["iso"])
    n = len(idx)
    dry = np.maximum(0, -x[:, :, 2])
    g, y, mult, sig = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((nc, 2)), np.zeros((n, 2))
    for k in range(2):
        z = rng.normal(size=nc)
        if t["nu_m"] is not None:
            z = z / np.sqrt(np.random.default_rng(12000 + 10 * k + int(1e3 * t["nu_m"][k])).chisquare(t["nu_m"][k], nc) / t["nu_m"][k])
            z = np.clip(z, -4, 4)  # a t with nu 2 gives ln m beyond 7 at the largest spreads; real fits show at most about 2.5 scale units
        mult[:, k] = np.exp(cov @ np.array(t["beta"][k]) + t["m_sd"][k] * z)
        if SHARED and k == 1:  # v10: yield takes area's multipliers (its own draw above is made and discarded, so later draws are unchanged)
            mult[:, 1] = mult[:, 0]
        low = (mult[idx, k][:, None] * curve(x[:, :, k], t["curves"][k])).min()
        for name in ("lin", "drop", "wet", "quad"):  # v8: the curve (not the spread) is scaled so that no loss is worse than -2.5 ln
            t["curves"][k][name] *= min(1.0, 2.5 / max(-low, 1e-9))
        part = mult[idx, k][:, None] * curve(x[:, :, k], t["curves"][k])
        part = part + (t["long"][k][0] + t["long"][k][1] * cov[idx, 1])[:, None] * dry
        g[:, k] = part[:, 0]
        sig[:, k] = np.exp(t["s_m"][k] + t["s_sd"][k] * rng.normal(size=nc))[idx]
        y[:, k] = (
            rng.normal(0, t["a_sd"], nc)[idx] + rng.normal(0, t["tau"][k], len(data["years"]))[data["yidx"]]
            + part[:, 0] - t["kappa"] * part[:, 1:].mean(axis=1)
        )  # fmt: skip
    z = rng.multivariate_normal([0, 0], [[1, t["rho"]], [t["rho"], 1]], n)
    e = z / np.sqrt(rng.chisquare(t["nu"], n) / t["nu"])[:, None]
    return y + sig * e, g, mult


def real_like(i: int, data: dict) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """20 Dec, for v11c: a weak area curve for the typical country and five countries with a very strong area response (ln multiplier 3 to 4.2),
    drawn among those with at least three harvests with sowing SPEI-3 below -1.5. Sizes near those of the real fits. Returns t, y, g, mult.
    Sets 0, 2 the area curve is a sudden drop; 1, 3 an even fall: both within the model's assumptions (one curve shape, t errors).
    Sets 4, 5 break them (rule 4). 4: every country has its own area threshold (-2.2 to -1) and its own yield power (1.3 to 3).
    5: the multiplier acts on the dryness, not on the loss, and losses level off (at -0.8 area, -0.9 yield), and the errors are skewed to losses."""
    rng = np.random.default_rng(20000 + i)
    x, idx, cov, nc, n = data["x"], data["idx"], data["cov"], len(data["iso"]), len(data["idx"])
    kind = ["drop", "even", "drop", "even", "own_shapes", "levels_off"][i]
    beta, r = [[-0.57, -0.30], [-0.65, -0.43]], 0.3
    z = np.clip(rng.multivariate_normal([0, 0], [[1, r], [r, 1]], nc), -2.2, 2.2)
    ln_m = np.column_stack([cov @ np.array(beta[0]) + 1.0 * z[:, 0], cov @ np.array(beta[1]) + 1.5 * z[:, 1]])
    seen = np.array([((idx == c) & (x[:, 0, 0] < -1.5)).sum() for c in range(nc)])
    strong = rng.choice(np.flatnonzero(seen >= 3), 5, replace=False)
    ln_m[strong, 0] = rng.uniform(3.0, 4.2, 5)
    mult = np.exp(ln_m)
    flat = {"lin": 0.0, "drop": 0.0, "thr": -1.7, "width": 0.1, "wet": 0.0, "quad": 0.0, "power": 2.0}
    area = flat | ({"quad": 0.003} if kind == "even" else {"drop": 0.012, "thr": float(rng.uniform(-1.9, -1.5))})
    yld = flat | {"lin": 0.008, "quad": 0.005, "wet": 0.005}
    thr, power = rng.uniform(-2.2, -1.0, nc), rng.uniform(1.3, 3, nc)

    def effect(v: np.ndarray, k: int, c: np.ndarray | None) -> np.ndarray:
        """Multiplier x curve at v for countries c; c = None: the typical country (multiplier 1, middle shape)."""
        m = 1.0 if c is None else mult[c, k][:, None]
        if kind == "levels_off":
            cap, rate = ((0.8, 0.003), (0.9, 0.010))[k]
            return -cap * (1 - np.exp(-m * rate / cap * np.maximum(0, -v) ** 2))
        if kind == "own_shapes" and k == 0:
            return m * curve(v, area | {"thr": -1.6 if c is None else thr[c][:, None]})
        if kind == "own_shapes":
            return m * curve(v, yld | {"power": 2.15 if c is None else power[c][:, None]})
        return m * curve(v, (area, yld)[k])

    for k in range(2):  # as in ``make``: no loss worse than -2.5 ln. Here the largest multipliers are lowered, the typical curve stays
        low = effect(x[:, :, k], k, idx).min(axis=1)
        worst = np.minimum.reduceat(low, np.flatnonzero(np.r_[True, np.diff(idx) > 0]))
        mult[:, k] *= np.minimum(1.0, 2.5 / np.maximum(-worst, 1e-9))
    t: dict = {
        "kind": kind, "nu": 4.2, "rho": 0.0, "kappa": 1.1, "beta": beta, "long": [[0.0, -0.006], [-0.002, -0.003]], "m_sd": np.log(mult).std(0).tolist(),
        "nu_m": None, "r_m": float(np.corrcoef(np.log(mult).T)[0, 1]), "strong": [str(data["iso"][c]) for c in strong], "curves": [area, yld],
        "typical": [effect(GRID[None], k, None)[0].tolist() for k in range(2)],
    }  # fmt: skip
    dry, g, y, sig = np.maximum(0, -x[:, :, 2]), np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
    for k in range(2):
        part = effect(x[:, :, k], k, idx) + (t["long"][k][0] + t["long"][k][1] * cov[idx, 1])[:, None] * dry
        g[:, k] = part[:, 0]
        sig[:, k] = np.exp(np.log((0.05, 0.10)[k]) + 0.6 * rng.normal(size=nc))[idx]
        y[:, k] = rng.normal(0, 0.03, nc)[idx] + rng.normal(0, 0.012, len(data["years"]))[data["yidx"]] + part[:, 0] - t["kappa"] * part[:, 1:].mean(axis=1)
    e = rng.normal(size=(n, 2)) / np.sqrt(rng.chisquare(t["nu"], n) / t["nu"])[:, None]
    if kind == "levels_off":  # losses have the longer tail: exponential-type, mean 0, unit SD before the common heavy-tail factor
        e = (1.0 - rng.gamma(2.0, 1 / np.sqrt(2.0), (n, 2)) + (np.sqrt(2.0) - 1.0)) / np.sqrt(rng.chisquare(t["nu"], n) / t["nu"])[:, None]
    return t, y + sig * e, g, mult


def row(i: int, kind: str, name: str, draws: np.ndarray, true: float) -> dict:
    lo, med, hi = np.quantile(draws, [0.055, 0.5, 0.945])
    inside = bool(lo <= true <= hi)
    return {"set": i, "kind": kind, "name": name, "true": float(true), "median": float(med), "lo": float(lo), "hi": float(hi), "inside": inside}


def run(i: int, data: dict) -> tuple[dict, dict]:
    rng = np.random.default_rng(1300 + i)
    if REAL:
        t, y, g, _ = real_like(i, data)
    else:
        t = truth(i, rng)
        y, g, _ = make(t, data, rng)
    start = time.time()
    extra = {"draws": DRAWS} if DRAWS else {}
    p = jm.sample(data, y, seed=i + 1, keep=jm.SAMPLE["chains"] * (DRAWS or jm.SAMPLE["draws"]), **extra)
    rows, totals = [], {}
    for k, kind in enumerate(jm.KINDS):
        fit = jm.response(p, kind, GRID)
        totals |= {f"f_{kind}({v:g})": fit[:, j] for j, v in enumerate(GRID)}
        for j, v in enumerate(GRID):
            rows.append(row(i, t["kind"], f"f_{kind}({v:g})", fit[:, j], t["typical"][k][j] if REAL else float(curve(v, t["curves"][k]))))
        for j, label in enumerate(("arid", "irr")):
            rows.append(row(i, t["kind"], f"beta_{kind}_{label}", p[f"beta_{kind}"][:, j], t["beta"][k][j]))
        for j, label in enumerate(("long", "longirr")):
            rows.append(row(i, t["kind"], f"{label}_{kind}", p[f"long_{kind}"][:, j], t["long"][k][j]))
        rows.append(row(i, t["kind"], f"m_sd_{kind}", p[f"m_sd_{kind}"], t["m_sd"][k]))
        if HEAVY and t["nu_m"] is not None:
            rows.append(row(i, t["kind"], f"nu_m_{kind}", p[f"nu_m_{kind}"], t["nu_m"][k]))
    for name in ("nu", "rho", "kappa"):
        rows.append(row(i, t["kind"], name, p[name], t[name]))
    if "r_m" in p and t["kind"] != "none":  # v11: correlation of the two multipliers (true 0 in the v9b truth, 1 in the v10 truth)
        rows.append(row(i, t["kind"], "r_m", p["r_m"], t["r_m"] if REAL else 1.0 if SHARED else 0.0))
    prod = g.sum(axis=1)
    iso, year = data["rows"]["ISO"].to_numpy(), data["rows"]["year"].to_numpy()
    sel = {"mean_effect_dry": data["x"][:, 0, 1] < -1.5, "effect_MAR2022": (iso == "MAR") & (year == 2022)}
    if (prod < -0.2).sum() >= 20:
        sel["mean_effect_severe"] = prod < -0.2
    for name, r in sel.items():
        now = jm.effects(p, data["x"][r], data["idx"][r], data["cov"])[0].mean(axis=1)  # draws, outcome
        totals[name] = now.sum(axis=1)
        rows.append(row(i, t["kind"], name, totals[name], prod[r].mean()))
        if name == "mean_effect_dry" and t["kind"] != "none":
            rows.append(row(i, t["kind"], "area_share_dry", now[:, 0] / now.sum(axis=1), g[r, 0].sum() / prod[r].sum()))
    # severe quantities, with the rows chosen by the truth (above), by the estimate, by the recorded loss as in step 4, and by the hazard
    thin = {k: (v[:: len(v) // 1000] if v.ndim and len(v) >= 1000 else v) for k, v in p.items()}
    parts = [slice(lo, lo + 1000) for lo in range(0, len(prod), 1000)]
    every = np.hstack([jm.effects(thin, data["x"][r], data["idx"][r], data["cov"])[0].sum(-1).astype(np.float32) for r in parts])
    low, high = np.quantile(every, [0.055, 0.945], axis=0)
    hit = (low <= prod) & (prod <= high)
    season, loss, groups = data["x"][:, 0, 1], y.sum(axis=1), {}
    picks = {
        "severe_by_truth": prod < -0.2,
        "severe_by_estimate": np.median(every, axis=0) < -0.2,
        "severe_by_record": (loss < -0.2) & (season < -1.5),
        "record_worst20": np.isin(np.arange(len(loss)), np.flatnonzero(season < -1.5)[np.argsort(loss[season < -1.5])[:20]]),
        "season_below_2": season < -2,
        "any_below_2.5": (data["x"][:, 0, :2] < -2.5).any(axis=1),
    }
    for name, r in picks.items():
        if r.sum() >= 5:
            rows.append(row(i, t["kind"], name, every[:, r].mean(axis=1), prod[r].mean()))
            groups[name] = {"rows": int(r.sum()), "rows_inside": float(hit[r].mean())}
    rhat, ess = jm.convergence(np.column_stack(list(totals.values())))
    total_fit = {n: [float(a), float(b)] for n, a, b in zip(totals, rhat, ess, strict=True)}
    return {
        "truth": t, "rows": rows, "totals": total_fit, "rhat": float(p["rhat"]), "worst": str(p["worst"]), "ess": float(p["ess"]),
        "rhat_all": float(p["rhat_all"]), "worst_all": str(p["worst_all"]), "n_above": int(p["n_above"]), "ess_all": float(p["ess_all"]),
        "groups": groups, "centred": p["centred"].tolist(), "steps": p["steps"].tolist(),
        "divergences": int(p["divergences"]), "seconds": time.time() - start,
    }, p  # fmt: skip


def table(store: Path) -> None:
    sets = [json.loads(f.read_text()) for f in sorted(store.glob("set_*.json"))]
    t = pl.DataFrame([r for s in sets for r in s["rows"]])
    t.write_csv(RESULTS / f"{store.name}.csv")
    with pl.Config(tbl_rows=80, tbl_width_chars=160, float_precision=3):
        print(len(sets), "sets; r-hat", [round(s["rhat"], 3) for s in sets], "worst", {s["worst"] for s in sets})
        worst = [max(s["totals"].items(), key=lambda v: v[1][0]) for s in sets]
        print("totals (curves and drought part): worst r-hat", [(n, round(v[0], 3)) for n, v in worst])
        print("totals: smallest bulk ESS", [round(min(v[1] for v in s["totals"].values())) for s in sets])
        print("pieces: smallest bulk ESS", [round(s["ess"]) for s in sets])
        print("divergences", [s["divergences"] for s in sets], "seconds", [round(s["seconds"]) for s in sets])
        print(
            t.with_columns((pl.col("median") - pl.col("true")).alias("err"))
            .group_by("name", maintain_order=True)
            .agg(pl.len().alias("sets"), pl.col("inside").mean().alias("coverage"), pl.col("err").mean().alias("bias"),
                 pl.col("err").abs().mean().alias("abs_err"), pl.col("true").mean(), pl.col("median").mean())
        )  # fmt: skip


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    store = RESULTS / f"sim{TAG}"
    store.mkdir(parents=True, exist_ok=True)
    first, last = (int(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (0, 20)
    data = jm.load()
    _log.info("rows %d, countries %d", len(data["idx"]), len(data["iso"]))
    for i in range(first, last):
        path = store / f"set_{i:02d}.json"
        if path.exists():
            continue
        if PAUSE.exists():
            _log.info("pause flag: stopping before set %d", i)
            return
        out, draws = run(i, data)
        np.savez(store / f"draws_{i:02d}.npz", **{k: v.astype(np.float32) if v.ndim and v.dtype.kind == "f" else v for k, v in draws.items()})
        path.write_text(json.dumps(out))
        _log.info("set %d (%s): r-hat %.3f (%s), all %.3f (%s, %d above 1.01, ess %.0f), divergences %d, %.0f s", i, out["truth"]["kind"], out["rhat"], out["worst"], out["rhat_all"], out["worst_all"], out["n_above"], out["ess_all"], out["divergences"], out["seconds"])
    if last - first != 1:
        table(store)


if __name__ == "__main__":
    main()
