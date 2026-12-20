"""
v11 exact check of the multiplier block (``joint_model_corr.Redraw``), before any v11 simulated set (coordinator, 17 Dec). Everything
outside the block is held at the true values of a simulated set with separate true multipliers (the v9b truth); the block is then the
whole chain, and its draws must follow the exact target, computed here independently.
    A  scales and lam held fixed: the two redraws (area given yield, yield given area). Reference: per country, likelihood x bivariate
       Normal prior on a 2-D grid. Chains start at the exact medians.
    C  as A, chains start at prior +-15 scales.
    F  the placebo's form: scales fixed (``fixed``), lam drawn each step. Reference: per country, likelihood x bivariate t prior, 2-D grid.
    S  the new spread move with data: the area multipliers, ln m_sd_area (scale step limited to it, and ``spread_move``) and lam move; yield
       multipliers, the other scales and nu_m are held. Reference: 1-D grid over ln m_sd_area; with lam integrated out each country's area
       effect given its yield effect is t(nu_m + 1); each country's integral by quadrature, its marginals mixed over the grid.
       (First version, 17 Dec, held lam fixed and switched the scale step off: then only the spread move could change the spread, and with
       random w it was accepted in 2% of steps, so the chain could not travel; the check was changed before any full run.)
    P  the whole block (redraws, scale step, lam, spread moves) with the data switched off (curve part 0): the target is then the prior,
       sampled exactly by Monte Carlo for reference; checks the scale step's collapsed density and every Jacobian.
r_m is set to 0.5 and rho to 0.3, so that both couplings are away from 0. The coordinates (w, knee) are drawn at random per country, since
they must not matter (w also sets how far the spread move carries each country). Scored per country and outcome: chain mean minus exact
mean in Monte Carlo standard errors (50 batch means) and the 10/50/90% quantiles in exact SD.
Usage: ``pixi run python -I experiments/drought_structure/check_redraw_corr.py <A|C|F|S|P> <set> <iterations> [nu_m (F, P)] [w (P)]``
First full run (17 Dec): A, C, F, S passed; P was borderline (area spread 90% quantile 0.60 against 0.42, about 3 MC se, chains slow with
random w). Rerun: P with w = 0 for every country (fast mixing in the prior) and longer, and the largest quantile errors named.
"""

import importlib.util
import os
import sys

from pathlib import Path

import numpy as np

from scipy.special import logsumexp

os.environ["DROUGHT_SAMPLER"] = "corr"
_spec = importlib.util.spec_from_file_location("sim", Path(__file__).resolve().parent / "simulate.py")
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)  # type: ignore[union-attr]
jm = sim.jm
RHO, R_M = 0.3, 0.5


def _rng_after_truth(i: int) -> np.random.Generator:
    rng = np.random.default_rng(1300 + i)
    sim.truth(i, rng)
    return rng


def point(i: int, rng: np.random.Generator, nu_m: float) -> tuple[dict, dict, np.ndarray, dict, np.ndarray]:
    d = jm.load()
    t = sim.truth(i, np.random.default_rng(1300 + i))
    y, _, mult = sim.make(t, d, _rng_after_truth(i))
    nc = len(d["iso"])
    tune = jm.start_tune(d, y)
    tune["w"] = rng.uniform(0, 1, (nc, 2))
    tune["knee"] = rng.uniform(-1, 4, (nc, 2))
    grid = np.linspace(-3, 3, 241)
    b = jm.basis(grid) @ jm._ROTATE
    rr = (R_M - jm.R_LO) / (jm.R_HI - jm.R_LO)
    q: dict = {
        "nu_1_log__": np.array(np.log(t["nu"] - 1)), "rho_interval__": np.array(np.log((RHO + 0.95) / (0.95 - RHO))),
        "kappa": np.array(t["kappa"]), "r_m_interval__": np.array(np.log(rr / (1 - rr))), "nu_m_1_log__": np.array(np.log(nu_m - 1)),
        "lam_log__": -np.log(rng.gamma(nu_m / 2, 2 / nu_m, nc)),
    }  # fmt: skip
    for k, o in enumerate(jm.KINDS):
        q |= {
            f"beta_{o}": np.array(t["beta"][k]), f"m_sd_{o}_log__": np.array(np.log(t["m_sd"][k])),
            f"u_{o}": np.linalg.lstsq(b, sim.curve(grid, t["curves"][k]), rcond=None)[0], f"long_{o}": np.array(t["long"][k]),
            f"a_{o}": np.zeros(nc), f"year_{o}": np.zeros(len(d["years"])), f"ln_s_{o}": t["s_m"][k] + t["s_sd"][k] * rng.normal(size=nc),
        }  # fmt: skip
    return d, q, y, tune, np.clip(np.log(mult), -20, 20)


class Null(jm.Redraw):
    """Case P: the curve part per unit of multiplier is 0, so the data say nothing about the block."""

    def _natural(self, q: dict, k: int) -> dict:
        return super()._natural(q, k) | {"unit": np.zeros(len(self.idx))}


def lik2(hop, parts: list, c: int, ga: np.ndarray, gy: np.ndarray, nu: float) -> np.ndarray:
    """ln likelihood of country c's rows on the grid ga x gy (both outcomes' ln m)."""
    bounds = np.r_[hop.first, len(hop.idx)]
    sl = slice(bounds[c], bounds[c + 1])
    ra = parts[0]["rest"][sl, None] - parts[0]["unit"][sl, None] * np.exp(np.minimum(ga, 50.0))[None]
    ry = parts[1]["rest"][sl, None] - parts[1]["unit"][sl, None] * np.exp(np.minimum(gy, 50.0))[None]
    z = (ra[:, :, None] ** 2 - 2 * RHO * ra[:, :, None] * ry[:, None, :] + ry[:, None, :] ** 2) / (1 - RHO**2)
    return -(nu + 2) / 2 * np.log1p(z / nu).sum(0)


def reference2(hop, parts: list, th: np.ndarray, lam: np.ndarray, nu: float, case: str, nu_m: float) -> dict:
    """Per country the exact joint of (ln m_area, ln m_yield) on a 2-D grid (A, C: Normal prior given lam; F: bivariate t prior)."""
    s, r, _ = hop.natural_scales(th)
    nc = len(hop.first)
    mean, sd, qs, edge = np.zeros((nc, 2)), np.zeros((nc, 2)), np.zeros((nc, 2, 3)), 0

    def logpost(c: int, ga: np.ndarray, gy: np.ndarray) -> np.ndarray:
        ea, ey = ga - parts[0]["prior"][c], gy - parts[1]["prior"][c]
        za, zy = ea[:, None] / s[0], ey[None] / s[1]
        qq = (za**2 - 2 * r * za * zy + zy**2) / (1 - r**2)
        pr = -0.5 * qq / lam[c] if case != "F" else -(nu_m + 2) / 2 * np.log1p(qq / nu_m)
        return lik2(hop, parts, c, ga, gy, nu) + pr

    for c in range(nc):
        width, n0 = (60.0, 321) if case == "F" else (12.0 * np.sqrt(lam[c]), 161)
        ga = parts[0]["prior"][c] + width * s[0] * np.linspace(-1, 1, n0)
        gy = parts[1]["prior"][c] + width * s[1] * np.linspace(-1, 1, n0)
        lp = logpost(c, ga, gy)
        on = lp > lp.max() - np.log(1e12 if case == "F" else 1e14)
        edge += int(on[0].any() or on[-1].any() or on[:, 0].any() or on[:, -1].any())
        ia, iy = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
        ga = np.linspace(ga[max(ia[0] - 2, 0)], ga[min(ia[-1] + 2, n0 - 1)], 241)
        gy = np.linspace(gy[max(iy[0] - 2, 0)], gy[min(iy[-1] + 2, n0 - 1)], 241)
        lp = logpost(c, ga, gy)
        w = np.exp(lp - lp.max())
        w /= w.sum()
        for k, (g, marg) in enumerate(((ga, w.sum(1)), (gy, w.sum(0)))):
            mean[c, k] = (g * marg).sum()
            sd[c, k] = np.sqrt(max((g**2 * marg).sum() - mean[c, k] ** 2, 1e-300))
            cdf = np.cumsum(marg) - marg / 2
            qs[c, k] = np.interp([0.1, 0.5, 0.9], cdf, g)
    if edge:
        print(f"   note: {edge} countries have mass above the trimming level at the edge of the wide grid")
    return {"mean": mean, "sd": sd, "q": qs}


def reference_s(hop, parts: list, ln_m: list, th: np.ndarray, lam: np.ndarray, nu: float) -> dict:
    """Case S: ln m_sd_area on a grid; per value, each country's integral over ln m_area (likelihood x conditional Normal prior)."""
    s, r, _ = hop.natural_scales(th)
    other = hop.other(parts, ln_m, 0)
    e_y = ln_m[1] - parts[1]["prior"]
    prior = parts[0]["prior"]

    v = hop.natural_scales(th)[2]
    zy2 = (e_y / s[1]) ** 2

    def cond(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # location and scale of the t(v + 1) conditional, (t grid, country)
        sa = np.exp(t)[:, None]
        return prior[None] + r * sa / s[1] * e_y[None], sa * np.sqrt((1 - r**2) * (v + zy2) / (v + 1))[None]

    def mass(t: np.ndarray, x: np.ndarray, lik: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, sd_ = cond(t)
        wq = np.log(np.gradient(x, axis=1))
        zz = (x[None] - m[:, :, None]) / sd_[:, :, None]
        lp = lik[None] - (v + 2) / 2 * np.log1p(zz**2 / (v + 1)) - np.log(sd_)[:, :, None] + wq[None]
        per = logsumexp(lp, axis=2)  # t x country
        tot = per.sum(1) - 0.5 * ((t - jm.SD_PRIOR[0]) / jm.SD_PRIOR[1]) ** 2
        return tot, lp - per[:, :, None]

    t = th[0] + np.linspace(-2.5, 2.5, 41)
    m, sd_ = cond(t)
    lo, hi = (m - 60 * sd_).min(0), (m + 60 * sd_).max(0)
    x = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 6001)[None]
    lik = hop.data_ll(x, parts[0], other, nu, RHO)
    tot, cl = mass(t, x, lik)
    keep_t = tot > tot.max() - np.log(1e12)
    if keep_t[0] or keep_t[-1]:
        print("   note: ln m_sd_area grid has mass at its edge")
    on = (cl + (tot - tot.max())[:, None, None] > -np.log(1e12)).any(0)
    lo = np.array([x[c, np.flatnonzero(on[c])[0]] for c in range(len(x))]) - 2 * (x[:, 1] - x[:, 0])
    hi = np.array([x[c, np.flatnonzero(on[c])[-1]] for c in range(len(x))]) + 2 * (x[:, 1] - x[:, 0])
    x = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 3001)[None]
    ia = np.flatnonzero(keep_t)
    t = np.linspace(t[max(ia[0] - 1, 0)], t[min(ia[-1] + 1, 40)], 61)
    lik = hop.data_ll(x, parts[0], other, nu, RHO)
    tot, cl = mass(t, x, lik)
    pt_ = np.exp(tot - tot.max())
    pt_ /= pt_.sum()
    w = (pt_[:, None, None] * np.exp(cl)).sum(0)  # country x x-grid
    w /= w.sum(1, keepdims=True)
    mean = (x * w).sum(1)
    sd = np.sqrt(np.maximum((x**2 * w).sum(1) - mean**2, 1e-300))
    cdf = np.cumsum(w, 1) - w / 2
    qs = np.stack([np.interp([0.1, 0.5, 0.9], cdf[c], x[c]) for c in range(len(x))])
    return {"mean": mean, "sd": sd, "q": qs, "t_q": np.interp([0.1, 0.5, 0.9], np.cumsum(pt_) - pt_ / 2, t)}


def score(name: str, ch: np.ndarray, mean: np.ndarray, sd: np.ndarray, qs: np.ndarray, labels: list[str]) -> None:
    """ch: iterations x items; mean, sd: items; qs: items x 3."""
    batches = ch.reshape(50, -1, ch.shape[1]).mean(1)
    se = batches.std(0, ddof=1) / np.sqrt(50)
    zc = (ch.mean(0) - mean) / np.maximum(se, 1e-12)
    dq = (np.quantile(ch, [0.1, 0.5, 0.9], axis=0).T - qs) / sd[:, None]
    n = ch.shape[1]
    worst = int(np.argmax(np.abs(zc)))
    print(f"{name}: mean error in MC SE |z| max {np.abs(zc).max():.2f} ({labels[worst]}), |z|>3 in {(np.abs(zc) > 3).sum()} of {n} "
          f"(about {n * 0.0027:.1f} by chance); quantile error 10/50/90 in exact SD: worst {np.abs(dq).max(0).round(3)}, "
          f"median {np.median(np.abs(dq), 0).round(3)}")
    for j in np.flatnonzero(np.abs(zc) > 3):
        print(f"   {labels[j]}: z {zc[j]:.2f}, quantile errors {dq[j].round(3)}, exact SD {sd[j]:.3g}")
    for j in np.argsort(-np.abs(dq).max(1))[:3]:  # 17 Dec: the largest quantile errors, named
        print(f"   largest quantile error {labels[j]}: {dq[j].round(3)}, z {zc[j]:.2f}, exact SD {sd[j]:.3g}, exact 10/50/90 {qs[j].round(3)}")


def run(case: str, i: int, iters: int, nu_m: float = 8.0, w: float | None = None) -> None:
    rng = np.random.default_rng(42)
    d, q0, y, tune, ln_true = point(i, rng, nu_m)
    if w is not None:  # 17 Dec, P only: every country's w set to this value (0: the spread move is fully non-centred)
        tune["w"][:] = w
    nc = len(d["iso"])
    fixed = None
    if case == "F":
        s = np.exp([float(q0["m_sd_area_log__"]), float(q0["m_sd_yield_log__"])])
        fixed = {"m_sd_area": s[0], "m_sd_yield": s[1], "r_m": R_M, "nu_m": nu_m}
    cls = Null if case == "P" else jm.Redraw
    with jm.build(d, y, tune) as model:
        hop = cls([model.rvs_to_values[model[f"m_raw_{k}"]] for k in jm.KINDS], d, y, tune, fixed=fixed, rng=7)
    if case in ("A", "C"):
        hop.SCALES = False
    if case == "S":
        hop.ONLY, hop.FREE = 0, (0,)
    nu = float(1 + np.exp(q0["nu_1_log__"]))
    th, lam = hop.theta(q0), np.exp(q0["lam_log__"])
    parts = [hop._natural(q0, k) for k in (0, 1)]
    labels = [f"{iso} {o}" for o in jm.KINDS for iso in d["iso"]]
    q = dict(q0)
    if case in ("A", "C", "F"):
        ref = reference2(hop, parts, th, lam, nu, case, nu_m)
        if case == "C":
            sd_c = np.exp(th[:2])[None] * np.sqrt(lam)[:, None]
            prior = np.column_stack([p["prior"] for p in parts])
            sign = np.where(np.arange(nc) % 2, 1.0, -1.0)[:, None] * np.array([1.0, -1.0])[None]
            start = prior + 15 * sd_c * sign
            start = np.clip(start, -600 - np.column_stack([p["size"] - p["knee"] for p in parts]), 600 - np.column_stack([p["size"] - p["knee"] for p in parts]))
        else:
            start = ref["q"][:, :, 1]
    elif case == "S":
        start = ln_true
    else:
        start = np.column_stack([p["prior"] for p in parts])
    for k, o in enumerate(jm.KINDS):
        q[f"m_raw_{o}"] = hop.to_raw(start[:, k], parts[k])
    ref_s = reference_s(hop, parts, [start[:, 0], start[:, 1]], th, lam, nu) if case == "S" else None
    burn = 1000
    keep = np.zeros((iters, nc, 2), np.float32)
    th_ch = np.zeros((iters, 4))
    stats: dict = {"redrawn": [], "nu_m_moved": [], "spread_moved": []}
    for it in range(-burn, iters):
        q, st = hop.step(q)
        if it < 0:
            continue
        pk = [hop._natural(q, k) for k in (0, 1)]
        for k, o in enumerate(jm.KINDS):
            keep[it, :, k] = hop.to_ln_m(q[f"m_raw_{o}"], pk[k])
        th_ch[it] = hop.theta(q)
        for n in stats:
            stats[n].append(st[0][n])
    print(f"case {case}, set {i}, {iters} iterations after {burn}; rho {RHO}, r_m {R_M}" + (f", nu_m {nu_m}" if case in ("F", "P") else "")
          + "; acceptance " + ", ".join(f"{n} {np.mean(v):.2f}" for n, v in stats.items()))
    if case in ("A", "C", "F"):
        ch = keep.reshape(iters, -1, order="F").astype(float)  # area countries, then yield countries
        score(case, ch, ref["mean"].T.ravel(), ref["sd"].T.ravel(), ref["q"].transpose(1, 0, 2).reshape(-1, 3), labels)
    elif case == "S":
        assert ref_s is not None
        score("S area multipliers", keep[:, :, 0].astype(float), ref_s["mean"], ref_s["sd"], ref_s["q"], labels[:nc])
        se_q = np.quantile(th_ch[:, 0].reshape(50, -1), [0.1, 0.5, 0.9], axis=1).std(1) / np.sqrt(50)
        print(f"   ln m_sd_area 10/50/90: chain {np.quantile(th_ch[:, 0], [0.1, 0.5, 0.9]).round(4)} (MC se about {se_q.round(4)}), "
              f"exact {ref_s['t_q'].round(4)}")
    else:
        prior = np.column_stack([p["prior"] for p in parts])
        e = (keep - prior[None]).astype(float)
        mc = np.random.default_rng(3)
        n = 400_000
        t_ = np.column_stack([mc.normal(*jm.SD_PRIOR, (n, 2)), np.zeros(n), np.log(mc.gamma(2, 10, n))])
        r_ = mc.uniform(jm.R_LO, jm.R_HI, n)
        t_[:, 2] = np.log((r_ - jm.R_LO) / (jm.R_HI - r_))
        v_ = 1 + np.exp(t_[:, 3])
        lam_ = 1 / mc.gamma(v_ / 2, 2 / v_)
        za = mc.normal(size=n)
        zy = r_ * za + np.sqrt(1 - r_**2) * mc.normal(size=n)
        ex = np.column_stack([za, zy]) * np.exp(t_[:, :2]) * np.sqrt(lam_)[:, None]
        ch_scale = np.column_stack([th_ch[:, 0], th_ch[:, 1], jm.R_LO + (jm.R_HI - jm.R_LO) / (1 + np.exp(-th_ch[:, 2])), th_ch[:, 3]])
        ex_scale = np.column_stack([t_[:, 0], t_[:, 1], r_, t_[:, 3]])
        names = ["ln m_sd_area", "ln m_sd_yield", "r_m", "ln(nu_m - 1)"]
        for j, nm in enumerate(names):
            c_ = ch_scale[:, j]
            b = c_.reshape(50, -1).mean(1)
            z = (c_.mean() - ex_scale[:, j].mean()) / (b.std(ddof=1) / np.sqrt(50))
            se_q = np.quantile(c_.reshape(50, -1), [0.1, 0.5, 0.9], axis=1).std(1) / np.sqrt(50)
            print(f"   {nm}: mean z {z:+.2f}; 10/50/90 chain {np.quantile(c_, [0.1, 0.5, 0.9]).round(3)} (MC se {se_q.round(3)}), "
                  f"exact {np.quantile(ex_scale[:, j], [0.1, 0.5, 0.9]).round(3)}")
        for k, o in enumerate(jm.KINDS):  # every country's effect has the same prior marginal: compare each country's quantiles with it
            qx = np.quantile(ex[:, k], [0.1, 0.5, 0.9])
            sdx = (qx[2] - qx[0]) / 2.563  # the SD of a Normal with this 10-90 range (the t prior may have no finite SD)
            qc = np.quantile(e[:, :, k], [0.1, 0.5, 0.9], axis=0).T
            print(f"   effects {o}: exact 10/50/90 {qx.round(3)}; per-country chain quantiles minus exact, in exact SD: worst "
                  f"{np.abs((qc - qx) / sdx).max(0).round(3)}, median {np.median(np.abs((qc - qx) / sdx), 0).round(3)}; pooled "
                  f"{((np.quantile(e[:, :, k], [0.1, 0.5, 0.9]) - qx) / sdx).round(3)}")
    sys.stdout.flush()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *(float(a) for a in sys.argv[4:6]))
