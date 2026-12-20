"""
v11b exact check (joint_model_corr2.Redraw), derived from check_redraw_corr.py; cases A, C, F, S and P are described there. Here S allows
only the moves that leave yield alone (no pair move, no r_m move, area spread move). New:
    R  r_m with data: both multipliers, lam and r_m move, spreads and nu_m held. Run with CHECK_R=0.97 and DROUGHT_TRUTH=shared, so that the
       posterior of r_m lies against its 0.99 bound. Reference: grid over r_m's coordinate; per country a 2-D integral of likelihood x
       bivariate t over (z_yield, the part of z_area it does not explain), on sinh-spaced grids, at two resolutions.
    J  both spreads moved by a common amount with data (tied multipliers, r_m held at CHECK_R); same quadrature over that amount.
    P  prior only, now also scored at the 1 and 99% points, so that r_m's bound is covered.
In R and J the error scales are doubled, so that the quadrature resolves every country. ``CHECK_V11=1`` runs v11's own block instead, to compare
effective sample sizes. The pilot information that sets the free sets is drawn at random over five decades: it must not matter.
Usage: ``pixi run python -I experiments/drought_structure/check_redraw_corr2.py <A|C|F|S|P|R|J> <set> <iterations> [nu_m] [w (P)]``
"""

import importlib.util
import os
import sys

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scipy.special import logsumexp

os.environ["DROUGHT_SAMPLER"] = "corr2"
_spec = importlib.util.spec_from_file_location("sim", Path(__file__).resolve().parent / "simulate.py")
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)  # type: ignore[union-attr]
jm = sim.jm
OUT = Path(__file__).resolve().parents[2] / "results" / "2026-12-13-drought-structure" / "check_corr2"
RHO, R_M = 0.3, float(os.environ.get("CHECK_R", "0.5"))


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


V11 = jm.Redraw.__mro__[1]
BLOCK = V11 if os.environ.get("CHECK_V11") else jm.Redraw


class Null(BLOCK):  # type: ignore[misc, valid-type]
    """Case P: the curve part per unit of multiplier is 0, so the data say nothing about the block."""

    def _natural(self, q: dict, k: int) -> dict:
        return super()._natural(q, k) | {"unit": np.zeros(len(self.idx))}


def lik2(hop, parts: list, c: int, ga: np.ndarray, gy: np.ndarray, nu: float) -> np.ndarray:
    """ln likelihood of country c's rows on the grid ga x gy (both outcomes' ln m)."""
    bounds = np.r_[hop.first, len(hop.idx)]
    sl = slice(bounds[c], bounds[c + 1])
    ea, ey = np.exp(np.minimum(ga, 50.0)), np.exp(np.minimum(gy, 50.0))
    out = np.zeros((len(ga), len(gy)))  # row by row, so that a fine grid fits in memory
    for ra0, ua, ry0, uy in zip(parts[0]["rest"][sl], parts[0]["unit"][sl], parts[1]["rest"][sl], parts[1]["unit"][sl], strict=True):
        ra, ry = (ra0 - ua * ea)[:, None], (ry0 - uy * ey)[None]
        out += np.log1p((ra**2 - 2 * RHO * ra * ry + ry**2) / (1 - RHO**2) / nu)
    return -(nu + 2) / 2 * out


def reference2(hop, parts: list, th: np.ndarray, lam: np.ndarray, nu: float, case: str, nu_m: float, size: int = 721) -> dict:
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
        ga = np.linspace(ga[max(ia[0] - 2, 0)], ga[min(ia[-1] + 2, n0 - 1)], size)
        gy = np.linspace(gy[max(iy[0] - 2, 0)], gy[min(iy[-1] + 2, n0 - 1)], size)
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
        out, per = np.empty((len(t), *x.shape)), np.empty(m.shape)
        for j in range(len(t)):  # one value of t at a time, for memory
            zz = (x - m[j, :, None]) / sd_[j, :, None]
            lp = lik - (v + 2) / 2 * np.log1p(zz**2 / (v + 1)) - np.log(sd_[j])[:, None] + wq
            per[j] = logsumexp(lp, axis=1)
            out[j] = lp - per[j][:, None]
        return per.sum(1) - 0.5 * ((t - jm.SD_PRIOR[0]) / jm.SD_PRIOR[1]) ** 2, out

    def likelihood(x: np.ndarray) -> np.ndarray:  # 250 grid points at a time, for memory
        return np.concatenate([hop.data_ll(x[:, j : j + 250], parts[0], other, nu, RHO) for j in range(0, x.shape[1], 250)], axis=1)

    t = th[0] + np.linspace(-2.5, 2.5, 41)
    m, sd_ = cond(t)
    lo, hi = (m - 60 * sd_).min(0), (m + 60 * sd_).max(0)
    x = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 6001)[None]
    lik = likelihood(x)
    tot, cl = mass(t, x, lik)
    keep_t = tot > tot.max() - np.log(1e12)
    if keep_t[0] or keep_t[-1]:
        print("   note: ln m_sd_area grid has mass at its edge")
    on = np.any([c_ > -np.log(1e12) - (t_ - tot.max()) for c_, t_ in zip(cl, tot, strict=True)], axis=0)
    lo = np.array([x[c, np.flatnonzero(on[c])[0]] for c in range(len(x))]) - 2 * (x[:, 1] - x[:, 0])
    hi = np.array([x[c, np.flatnonzero(on[c])[-1]] for c in range(len(x))]) + 2 * (x[:, 1] - x[:, 0])
    x = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 3001)[None]
    ia = np.flatnonzero(keep_t)
    t = np.linspace(t[max(ia[0] - 1, 0)], t[min(ia[-1] + 1, 40)], 61)
    lik = likelihood(x)
    tot, cl = mass(t, x, lik)
    pt_ = np.exp(tot - tot.max())
    pt_ /= pt_.sum()
    w = sum(p_ * np.exp(c_) for p_, c_ in zip(pt_, cl, strict=True))  # country x x-grid
    w /= w.sum(1, keepdims=True)
    mean = (x * w).sum(1)
    sd = np.sqrt(np.maximum((x**2 * w).sum(1) - mean**2, 1e-300))
    cdf = np.cumsum(w, 1) - w / 2
    qs = np.stack([np.interp([0.1, 0.5, 0.9], cdf[c], x[c]) for c in range(len(x))])
    return {"mean": mean, "sd": sd, "q": qs, "t_q": np.interp([0.1, 0.5, 0.9], np.cumsum(pt_) - pt_ / 2, t)}


def reference_grid(hop, parts: list, ths: np.ndarray, nu: float, nu_m: float, size: int) -> dict:
    """Cases R, J: ln mass of each row of ``ths`` (data x bivariate t prior of the effects, per country, 2-D quadrature) and the country
    means of ln m_yield and ln m_area given it."""
    nc, bounds = len(hop.first), np.r_[hop.first, len(hop.idx)]
    u = np.linspace(-np.arcsinh(120.0), np.arcsinh(120.0), size)
    g, w = np.sinh(u) / 3, np.log(np.cosh(u))  # +-40 prior scales, finest near 0; w: ln of the spacing up to a constant
    prior = -(nu_m + 2) / 2 * np.log1p((g[:, None] ** 2 + g[None] ** 2) / nu_m) + w[:, None] + w[None]  # z_yield x free part

    def one(th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s, r, _ = hop.natural_scales(th)
        za = r * g[:, None] + np.sqrt(1 - r**2) * g[None]
        out, mean = np.zeros(nc), np.zeros((nc, 2))
        for c in range(nc):
            sl = slice(bounds[c], bounds[c + 1])
            ma, my = parts[0]["prior"][c] + s[0] * za, parts[1]["prior"][c] + s[1] * g
            ea, ey = np.exp(np.minimum(ma, 50.0)), np.exp(np.minimum(my, 50.0))
            lp = prior.copy()
            for ra0, ua, ry0, uy in zip(parts[0]["rest"][sl], parts[0]["unit"][sl], parts[1]["rest"][sl], parts[1]["unit"][sl], strict=True):
                ra, ry = ra0 - ua * ea, (ry0 - uy * ey)[:, None]
                lp -= (nu + 2) / 2 * np.log1p((ra**2 - 2 * RHO * ra * ry + ry**2) / (1 - RHO**2) / nu)
            out[c] = logsumexp(lp)
            p = np.exp(lp - out[c])
            mean[c] = (p * ma).sum(), (p.sum(1) * my).sum()
        return out, mean

    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(one, ths))
    return {"mass": np.array([a.sum() for a, _ in res]), "mean": np.array([b for _, b in res])}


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
    at = [0.1, 0.5, 0.9]  # 19 Dec: the quantiles in MC SE too; before, only the mean was scored that way
    se_q = np.quantile(ch.reshape(50, -1, n), at, axis=1).std(1, ddof=1).T / np.sqrt(50)
    zq = dq * sd[:, None] / np.maximum(se_q, 1e-12)
    print(f"   quantile errors in MC SE (batches of {len(ch) // 50}): |z|>3 at 10/50/90 in {(np.abs(zq) > 3).sum(0)} of {n}, max {np.abs(zq).max(0).round(2)}")
    for j, a in np.argwhere(np.abs(zq) > 3):
        print(f"   {labels[j]} {at[a]:.0%} point: {zq[j, a]:+.2f} MC se, {dq[j, a]:+.3f} exact SD, exact 10/50/90 {qs[j].round(3)}")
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
    tune["info"], tune["s"] = 10 ** rng.uniform(-2, 3, (nc, 2)), np.array([1.0, 1.0])
    if w == 0:  # P with w = 0: what a pilot run finds when the data say nothing
        tune["info"][:] = 0.0
    if case in ("R", "J"):
        for o in jm.KINDS:
            q0[f"ln_s_{o}"] = q0[f"ln_s_{o}"] + np.log(2)
    fixed = None
    if case == "F":
        s = np.exp([float(q0["m_sd_area_log__"]), float(q0["m_sd_yield_log__"])])
        fixed = {"m_sd_area": s[0], "m_sd_yield": s[1], "r_m": R_M, "nu_m": nu_m}
    cls = Null if case == "P" else BLOCK
    with jm.build(d, y, tune) as model:
        hop = cls([model.rvs_to_values[model[f"m_raw_{k}"]] for k in jm.KINDS], d, y, tune, fixed=fixed, rng=int(os.environ.get("CHECK_SEED", "7")))
    if case in ("A", "C"):
        hop.SCALES = False
    if case == "S":
        hop.ONLY, hop.FREE = 0, (0,)
        hop.PAIR, hop.RMOVE, hop.SPREADS = False, False, ((0,),)
    if case == "R":
        hop.FREE, hop.SPREADS, hop.SPREAD = (2,), (), False
    if case == "J":
        hop.COMMON, hop.RMOVE, hop.SPREADS = True, False, ((0, 1),)
    nu = float(1 + np.exp(q0["nu_1_log__"]))
    th, lam = hop.theta(q0), np.exp(q0["lam_log__"])
    parts = [hop._natural(q0, k) for k in (0, 1)]
    labels = [f"{iso} {o}" for o in jm.KINDS for iso in d["iso"]]
    q = dict(q0)
    if case in ("A", "C", "F"):
        ref, coarse = (reference2(hop, parts, th, lam, nu, case, nu_m, size) for size in (721, 241))  # 19 Dec: 241 alone before
        shift = np.abs(coarse["q"] - ref["q"]) / ref["sd"][:, :, None]
        print(f"   reference, 241 against 721 grid points: largest quantile change at 10/50/90 {shift.max((0, 1)).round(4)} exact SD", flush=True)
        np.savez(OUT / f"reference_{case}_{i}_{R_M}.npz", fine=ref["q"], coarse=coarse["q"], sd=ref["sd"], mean=ref["mean"], iso=np.array(d["iso"], dtype=str))
        if case == "C":
            sd_c = np.exp(th[:2])[None] * np.sqrt(lam)[:, None]
            prior = np.column_stack([p["prior"] for p in parts])
            sign = np.where(np.arange(nc) % 2, 1.0, -1.0)[:, None] * np.array([1.0, -1.0])[None]
            start = prior + 15 * sd_c * sign
            start = np.clip(start, -600 - np.column_stack([p["size"] - p["knee"] for p in parts]), 600 - np.column_stack([p["size"] - p["knee"] for p in parts]))
        else:
            start = ref["q"][:, :, 1]
    elif case in ("S", "R", "J"):
        start = ln_true
    else:
        start = np.column_stack([p["prior"] for p in parts])
    for k, o in enumerate(jm.KINDS):
        q[f"m_raw_{o}"] = hop.to_raw(start[:, k], parts[k])
    ref_s = reference_s(hop, parts, [start[:, 0], start[:, 1]], th, lam, nu) if case == "S" else None
    burn = 1000
    keep = np.zeros((iters, nc, 2), np.float32)
    th_ch = np.zeros((iters, 4))
    stats: dict = {n: [] for n in hop.stats_dtypes_shapes}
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
    print(f"case {case}, set {i}, {iters} iterations after {burn}; rho {RHO}, r_m {R_M}" + (f", nu_m {nu_m}" if case in ("F", "P", "R", "J") else "")
          + "; acceptance " + ", ".join(f"{n} {np.mean(v):.2f}" for n, v in stats.items()))
    if case in ("S", "P", "R", "J"):
        ess = jm.convergence(th_ch[: iters // 4 * 4])[1]
        print("   effective draws per 1,000 iterations: " + ", ".join(f"{n} {v / iters * 1000:.1f}" for n, v in
              zip(("ln m_sd_area", "ln m_sd_yield", "r_m coordinate", "ln(nu_m - 1)"), ess, strict=True) if np.isfinite(v)))
    if case in ("R", "J"):
        x = np.linspace(0.5, 16, 63) if case == "R" else np.linspace(-1.0, 1.0, 41)
        ths = np.array([th + (np.array([0, 0, 1, 0]) * (v - th[2]) if case == "R" else np.array([1, 1, 0, 0]) * v) for v in x])
        got = th_ch[:, 2] if case == "R" else th_ch[:, 0] - th[0]
        lp_ = np.array([sum(jm._c._sig_log(t[2])) if case == "R" else -0.5 * (((t[:2] - jm.SD_PRIOR[0]) / jm.SD_PRIOR[1]) ** 2).sum() for t in ths])
        rough = reference_grid(hop, parts, ths, nu, nu_m, 121)["mass"] + lp_
        on = np.flatnonzero(rough > rough.max() - 16)
        lo, hi = x[max(on[0] - 1, 0)], x[min(on[-1] + 1, len(x) - 1)]
        x = np.linspace(lo, hi, 41)
        ths = np.array([th + (np.array([0, 0, 1, 0]) * (v - th[2]) if case == "R" else np.array([1, 1, 0, 0]) * v) for v in x])
        lp_ = np.array([sum(jm._c._sig_log(t[2])) if case == "R" else -0.5 * (((t[:2] - jm.SD_PRIOR[0]) / jm.SD_PRIOR[1]) ** 2).sum() for t in ths])
        at = [0.01, 0.1, 0.5, 0.9, 0.99]
        chq, seq = np.quantile(got, at), np.quantile(got.reshape(50, -1), at, axis=1).std(1, ddof=1) / np.sqrt(50)
        for size in (181, 361):  # 121 and 181 agree at r_m 0.5 but not at 0.97 (19 Dec: up to 0.05 in the coordinate)
            ref = reference_grid(hop, parts, ths, nu, nu_m, size)
            pw = np.exp(ref["mass"] + lp_ - (ref["mass"] + lp_).max())
            pw /= pw.sum()
            print(f"   {'r_m coordinate' if case == 'R' else 'common spread shift'} 1/10/50/90/99, quadrature with {size} points: exact "
                  f"{np.interp(at, np.cumsum(pw) - pw / 2, x).round(3)}, chain {chq.round(3)} (MC se about {seq.round(3)})")
            if case == "R":
                def to_r(v: np.ndarray) -> np.ndarray:
                    return (jm.R_LO + (jm.R_HI - jm.R_LO) / (1 + np.exp(-v))).round(4)

                print(f"      as r_m: exact {to_r(np.interp(at, np.cumsum(pw) - pw / 2, x))}, chain {to_r(chq)}")
            mean = (pw[:, None, None] * ref["mean"]).sum(0)
        ch = keep.reshape(iters, -1, order="F").astype(float)
        zc = (ch.mean(0) - mean.T.ravel()) / np.maximum(ch.reshape(50, -1, 2 * nc).mean(1).std(0, ddof=1) / np.sqrt(50), 1e-12)
        print(f"   country means, {2 * nc} multipliers: |z| max {np.abs(zc).max():.2f} ({labels[int(np.abs(zc).argmax())]}), |z|>3 in "
              f"{(np.abs(zc) > 3).sum()} (about {2 * nc * 0.0027:.1f} by chance)")
    elif case in ("A", "C", "F"):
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
            se_q = np.quantile(c_.reshape(50, -1), [0.01, 0.1, 0.5, 0.9, 0.99], axis=1).std(1) / np.sqrt(50)
            print(f"   {nm}: mean z {z:+.2f}; 1/10/50/90/99 chain {np.quantile(c_, [0.01, 0.1, 0.5, 0.9, 0.99]).round(3)} (MC se {se_q.round(3)}), "
                  f"exact {np.quantile(ex_scale[:, j], [0.01, 0.1, 0.5, 0.9, 0.99]).round(3)}")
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
