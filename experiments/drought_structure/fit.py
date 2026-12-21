"""
Task 13c, step 3: fits on the full data (harvest years 1986-2024) and the comparison with B3.

Fits (each saved when done and skipped on a rerun; stops between fits on the pause flag):
    main      joint model, cereal-area-weighted hazards
    base      the same model with every hazard set to 0 (no drought part)
    placebo   the sowing and growing-season hazards replaced by next year's; this year's SPEI-24 kept (next year's SPEI-24 would overlap
              this year's season) and the lagged part of the baseline term switched off (it uses real past hazards)
    land      joint model, hazards averaged over the whole country (as B3 weighted them)
    b3        B3's own model (``b3_model.build``) and hazard, refitted on the same rows including 2024
    b3_crop   B3's model with its SPEI-6 at harvest weighted by cereal area (separates the weighting from the structure)
Score: PSIS-LOO of production (ln deviation), the only outcome B3 has. For the joint model the whole row (area and yield) is left out and
the exact production density is scored; the importance weights come from the joint density. Reported for all rows, the 5% of rows with the
lowest recorded production deviation, and the 5% driest rows (selecting on the recorded outcome alone rewards wide errors).

Usage: ``pixi run python -I experiments/drought_structure/fit.py [smoke] [fit name ... | tables]``  (one process per fit keeps memory down)
Output: results/2026-12-13-drought-structure/fits/*.npz, loo.csv, loo_pointwise.parquet, pieces.csv, curves.csv
"""

import gc
import importlib.util
import logging
import os
import sys

from pathlib import Path

import numpy as np
import polars as pl

from arviz_stats.base import array_stats
from scipy.special import logsumexp
from scipy.stats import t as student


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


SAMPLER = os.environ.get("DROUGHT_SAMPLER", "")  # "spread": joint_model_spread.py, same model with the joint spread move; output fits_spread/
# "heavy": v9b (joint_model_heavy.py), fits_heavy/; "shared": v10, one multiplier for both outcomes (joint_model_shared.py), fits_shared/
# "corr": v11, separate multipliers linked by a learned correlation (joint_model_corr.py), fits_corr/; "corr2": v11b, same model, new sampler moves, fits_corr2/; "corr3": v11c, one more move, fits_corr3/
jm = _load("joint_model", f"experiments/drought_structure/joint_model{'_' + SAMPLER if SAMPLER else ''}.py")
RESULTS = Path("results/2026-12-13-drought-structure")
PAUSE = Path("/home/jan/work/coord/pause-drought")
DRAWS = int(os.environ.get("DROUGHT_DRAWS", "0"))  # 16 Dec (Jan): 1,500 draws per chain for the v9b real fits; 0 = the model's default
DRAWN = {"draws": DRAWS} if DRAWS else {}
FLOOR, SPLIT = 0.003, 3.0  # bend flags, set before the v9b real fits: median below FLOOR; chain medians more than SPLIT times apart
JOINT = ("main", "base", "placebo", "land")
B3 = ("b3", "b3_crop")
GRID = np.arange(-3.0, 2.51, 0.25)
_log = logging.getLogger("fit")


def data_for(kind: str) -> dict:
    """Same rows for every fit: the rows with next year's hazards missing (2024) are dropped from the placebo only."""
    d = jm.load("land" if kind == "land" else "crop")
    if kind == "base":
        d["x"] = np.zeros_like(d["x"])
    if kind == "placebo":
        nxt = jm.load("crop", shift=1)
        assert (nxt["iso"] == d["iso"]).all()
        x = np.zeros_like(nxt["x"])
        x[:, 0, :2] = nxt["x"][:, 0, :2]
        key = d["rows"].select("ISO", "year").with_row_index("i")
        here = nxt["rows"].select("ISO", "year").join(key, on=["ISO", "year"], how="left", maintain_order="left")["i"].to_numpy()
        x[:, 0, 2] = d["x"][here, 0, 2]
        nxt["x"] = x
        return nxt
    return d


def b3_rows(kind: str) -> pl.DataFrame:
    d = jm.load("crop")["rows"]
    if kind == "b3_crop":
        d = d.with_columns(pl.col("harv6_crop").alias("s"), (-1 - pl.col("harv6_crop")).clip(0).alias("d"))
    assert d.select("s", "d", "income_group", "d_prod").null_count().sum_horizontal()[0] == 0
    return d


def fit_b3(kind: str, smoke: bool) -> dict:
    import arviz as az
    import pymc as pm

    b3m = _load("b3_model", "experiments/drought_output/b3_model.py")
    d = b3_rows(kind)
    opts = {"chains": 2, "draws": 100, "tune": 150} if smoke else {**jm.SAMPLE, **DRAWN, "target_accept": 0.99}  # 136 divergences at 0.95; the model itself stays as it was
    with b3m.build(d, "d_prod", b3m.TERMS):
        idata = pm.sample(**opts, random_seed=1, nuts_sampler="nutpie", nuts_sampler_kwargs=dict(jm.LOW_RANK), progressbar=False)
    out = {v: idata.posterior[v].stack(s=("chain", "draw")).transpose("s", ...).to_numpy() for v in ("a", "sigma", "year", "b")}
    s = az.summary(idata, var_names=["b_mu", "beta_cov", "sd_income", "sd_country", "avg"], round_to="none")
    out["rhat"], out["worst"] = np.array(float(s["r_hat"].max())), np.array("slopes")
    out["divergences"] = np.array(int(idata.sample_stats["diverging"].sum()))
    return out


def b3_loglik(p: dict, d: pl.DataFrame, sel: slice) -> np.ndarray:
    idx = np.unique(d["ISO"].to_numpy(), return_inverse=True)[1][sel]
    yidx = np.unique(d["year"].to_numpy(), return_inverse=True)[1][sel]
    h = d.select("s", "d").to_numpy()[sel]
    mu = p["a"][:, idx] + p["year"][:, yidx] + (p["b"][:, idx] * h[None]).sum(-1)
    return student.logpdf(d["d_prod"].to_numpy()[sel][None], 5.0, loc=mu, scale=p["sigma"][:, idx])


def part(data: dict, sel: slice) -> dict:
    return data | {k: data[k][sel] for k in ("idx", "yidx", "x", "y")}


def loo(kind: str, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out log score of production per row, and the Pareto k of the importance weights."""
    data = data_for(kind) if kind in JOINT else None
    d = b3_rows(kind) if kind in B3 else data["rows"]
    n = d.height
    score, k = np.zeros(n), np.zeros(n)
    for start in range(0, n, 400):
        sel = slice(start, min(start + 400, n))
        joint, prod = jm.loglik(p, part(data, sel)) if data is not None else [b3_loglik(p, d, sel)] * 2
        lw, kk = array_stats.psislw(joint, axis=0)
        lw = np.moveaxis(lw, -1, 0)  # arviz returns the draws last
        lw = lw - logsumexp(lw, axis=0)
        score[sel], k[sel] = logsumexp(lw + prod, axis=0), kk
    return score, k


def bend_flags(b: np.ndarray, chains: int) -> tuple[tuple[bool, bool], np.ndarray]:
    """FLOOR: median bend below FLOOR. SPLIT: the chains' medians differ more than SPLIT times. Draws must be stored in chain order."""
    med = np.median(b.reshape(chains, -1), axis=1)
    return (bool(np.median(b) < FLOOR), bool(med.max() / med.min() > SPLIT)), med


def q(x: np.ndarray) -> dict:
    lo, med, hi = np.quantile(x, [0.055, 0.5, 0.945])
    return {"median": float(med), "lo": float(lo), "hi": float(hi), "p_positive": float((x > 0).mean())}


def tables(store: Path, out: Path, chains: int = 4) -> None:
    done = [k for k in (*JOINT, *B3) if (store / f"{k}.npz").exists()]
    main = jm.load("crop")
    rows = main["rows"].select("ISO", "year", "d_prod", "grow_crop", "pre_crop")
    pieces, curves = [], []
    for kind in done:
        p = dict(np.load(store / f"{kind}.npz"))
        d = b3_rows(kind) if kind in B3 else data_for(kind)["rows"]
        s, k = loo(kind, p)
        rows = rows.join(
            d.select("ISO", "year").with_columns(pl.Series(f"loo_{kind}", s), pl.Series(f"k_{kind}", k)),
            on=["ISO", "year"], how="left", maintain_order="left",
        )  # fmt: skip
        pieces.append({"fit": kind, "name": "rhat_max", "median": float(p["rhat"]), "lo": None, "hi": None, "p_positive": None})
        pieces.append({"fit": kind, "name": "divergences", "median": float(p["divergences"]), "lo": None, "hi": None, "p_positive": None})
        if "rhat_all" in p:
            for name in ("ess", "rhat_all", "n_above", "ess_all"):
                pieces.append({"fit": kind, "name": f"{name} ({p['worst_all']})" if name == "rhat_all" else name, "median": float(p[name])})
        if kind in ("main", "placebo", "land"):
            dat = data_for(kind)
            for name in ("nu", "rho", "kappa", *(("r_m",) if "r_m" in p else ())):  # r_m: v11, correlation of area and yield multipliers
                pieces.append({"fit": kind, "name": name, **q(p[name])})
            for o in jm.KINDS:
                for j, lab in enumerate(("aridity", "irrigation")):
                    pieces.append({"fit": kind, "name": f"{o}: ln multiplier per SD of {lab}", **q(p[f"beta_{o}"][:, j])})
                for j, lab in enumerate(("multi-year dryness", "multi-year dryness x irrigation")):
                    pieces.append({"fit": kind, "name": f"{o}: {lab}", **q(p[f"long_{o}"][:, j])})
                for lab in ("bend", "m_sd"):
                    pieces.append({"fit": kind, "name": f"{o}: {lab}", **q(p[f"{lab}_{o}"])})
                if f"nu_m_{o}" in p:
                    pieces.append({"fit": kind, "name": f"{o}: nu_m (from the prior, see simulations)", **q(p[f"nu_m_{o}"])})
                (fl, sp), med = bend_flags(p[f"bend_{o}"], chains)
                pieces.append({"fit": kind, "name": f"{o}: bend chain medians {[round(float(v), 4) for v in med]}", "median": float(fl or sp),
                               "lo": float(fl), "hi": float(sp), "p_positive": None})  # median 1 = flagged; lo FLOOR, hi SPLIT
                f = jm.response(p, o, GRID)
                curves += [{"fit": kind, "outcome": o, "spei": float(v), **q(f[:, j])} for j, v in enumerate(GRID)]
                at = jm.response(p, o, np.array([-2.0, -1.0]))
                pieces.append({"fit": kind, "name": f"{o}: f(-2) - 2 f(-1) (negative = steeper in severe drought)", **q(at[:, 0] - 2 * at[:, 1])})
            tot = {f"{o}: f({v:g})": f_ for o in jm.KINDS for v, f_ in zip(GRID, jm.response(p, o, GRID).T, strict=True) if v != 0}
            for lab, sel in (("growing season SPEI < -1.5", dat["x"][:, 0, 1] < -1.5), ("sowing SPEI-3 < -1.5", dat["x"][:, 0, 0] < -1.5)):
                m = jm.effects(p, dat["x"][sel], dat["idx"][sel], dat["cov"])[0].mean(axis=1)  # draws, outcome
                tot[lab] = m.sum(1)
                pieces.append({"fit": kind, "name": f"mean effect on ln production, {lab}", **q(m.sum(1))})
                pieces.append({"fit": kind, "name": f"area share of the effect, {lab}", **q(m[:, 0] / m.sum(1))})
            r_, e_ = jm.convergence(np.column_stack(list(tot.values())), chains)
            pieces.append({"fit": kind, "name": f"totals: worst r-hat ({list(tot)[int(r_.argmax())]})", "median": float(r_.max())})
            pieces.append({"fit": kind, "name": "totals: smallest bulk ESS", "median": float(e_.min())})
        del p
        gc.collect()
    rows.write_parquet(out / "loo_pointwise.parquet")
    pl.DataFrame(pieces, infer_schema_length=None).write_csv(out / "pieces.csv")
    pl.DataFrame(curves).write_csv(out / "curves.csv")
    n5 = round(0.05 * rows.height)
    sets = {
        "all rows": rows,
        "worst 5% recorded": rows.sort("d_prod").head(n5),
        "driest 5% (growing season)": rows.sort("grow_crop").head(n5),
        "all rows with a placebo": rows.filter(pl.col("loo_placebo").is_not_null()) if "placebo" in done else rows.head(0),
    }
    res = []
    for label, r in sets.items():
        for a, b in (("main", "b3"), ("main", "b3_crop"), ("main", "base"), ("placebo", "base"), ("main", "placebo"), ("main", "land"), ("b3_crop", "b3"), ("base", "b3")):
            if a in done and b in done:
                diff = (r[f"loo_{a}"] - r[f"loo_{b}"]).drop_nulls().to_numpy()
                if len(diff):
                    res.append({"rows": label, "n": len(diff), "model": a, "against": b, "gain": float(diff.sum()), "se": float(np.sqrt(len(diff)) * diff.std())})
    if res:
        pl.DataFrame(res).write_csv(out / "loo.csv")
    with pl.Config(tbl_rows=200, tbl_width_chars=170, float_precision=3, fmt_str_lengths=80):
        if res:
            print(pl.DataFrame(res))
        print({k: int((rows[f"k_{k}"] > 0.7).sum()) for k in done}, "rows with Pareto k > 0.7")
        print(pl.DataFrame(pieces, infer_schema_length=None))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    smoke = "smoke" in sys.argv
    wanted = [a for a in sys.argv[1:] if a != "smoke"]  # fit names, or "tables"; nothing = everything
    out = RESULTS / "smoke" if smoke else RESULTS
    store = out / ("fits_" + SAMPLER if SAMPLER else "fits")
    store.mkdir(parents=True, exist_ok=True)
    for kind in (*JOINT, *B3):
        path = store / f"{kind}.npz"
        if path.exists() or (wanted and kind not in wanted):
            continue
        if PAUSE.exists():
            _log.info("pause flag: stopping before %s", kind)
            return
        if kind in B3:
            p = fit_b3(kind, smoke)
        else:
            extra = {"chains": 2, "draws": 100, "tune": 150} if smoke else DRAWN
            opts = {**jm.SAMPLE, **extra}
            fixed = {}
            if SAMPLER == "shared" and kind == "placebo":  # v10, fix 2 (Jan 16 Dec): spread and tail at the main fit's posterior medians
                if not (store / "main.npz").exists():
                    _log.info("placebo needs the main fit's spread: run main first")
                    continue
                m = np.load(store / "main.npz")
                fixed = {"fixed": {"m_sd": float(np.median(m["m_sd"])), "nu_m": float(np.median(m["nu_m"]))}}
                _log.info("placebo: spread and tail fixed at the main fit's posterior medians %s", fixed["fixed"])
            if SAMPLER in ("corr", "corr2", "corr3") and kind == "placebo":  # v11 (Jan 17 Dec): spreads, correlation and tail at the main fit's posterior medians
                if not (store / "main.npz").exists():
                    _log.info("placebo needs the main fit's spreads: run main first")
                    continue
                m = np.load(store / "main.npz")
                fixed = {"fixed": {n: float(np.median(m[n])) for n in jm.FIXED}}
                _log.info("placebo: spreads, correlation and tail fixed at the main fit's posterior medians %s", fixed["fixed"])
            p = jm.sample(data_for(kind), keep=opts["chains"] * opts["draws"], **extra, **fixed)  # every draw, in chain order
            for o in jm.KINDS:
                f, med = bend_flags(p[f"bend_{o}"], opts["chains"])
                _log.info("%s %s bend per chain %s%s%s", kind, o, [round(float(v), 4) for v in med], " FLOOR" if f[0] else "", " SPLIT" if f[1] else "")
        tmp = store / f".{kind}.tmp.npz"
        np.savez(tmp, **p)
        tmp.rename(path)
        _log.info("done %s: r-hat %.3f (%s), divergences %d", kind, float(p["rhat"]), str(p["worst"]), int(p["divergences"]))
        del p
        gc.collect()
    if not wanted or "tables" in wanted:
        tables(store, store if SAMPLER else out, 2 if smoke else 4)  # 17 Dec: v9b/v10 tables beside their fits (the v9b run overwrote v8's)


if __name__ == "__main__":
    main()
