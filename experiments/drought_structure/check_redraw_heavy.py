"""
v9 exact check of the multiplier redraw with per-country scales (``joint_model_heavy.Redraw``), asked for by the coordinator on 15 Dec
before any v9 real-data fit. All parameters except the multipliers (and in check B their scales) are held at the true values of a simulated
set; the redraw is then the whole chain, and its draws must follow the exact conditional, computed here by quadrature.
    A  scales held fixed (``Redraw.SCALES = False``), lam drawn once from InvGamma(nu_m / 2, nu_m / 2) so that the per-country scales
       differ widely; reference: per country, likelihood x Normal(prior, m_sd sqrt(lam)) on a fine grid.
    B  the full block (multipliers, lam, nu_m); reference: p(nu_m | rest) = prior(nu_m) prod_c int lik_c(x) t(x; nu_m, prior_c, m_sd) dx,
       and each country's ln m marginal mixed over it.
rho = 0 (the correlated path is unchanged since v8 and was checked then). Under the shared-nu bivariate t the outcomes are still not
independent, so each is checked alone (``Redraw.ONLY``), the other held at its true multipliers and its residual used in the reference;
the sampler's coordinates (w, knee) are drawn at random per country, since they must not matter. Scored: per country, chain mean minus
exact mean in Monte Carlo standard errors (batch means), and the 10/50/90% quantiles in exact SD; B also the nu_m quantiles.
Usage: ``pixi run python -I experiments/drought_structure/check_redraw_heavy.py <A|B> <set> <iterations>``
Output: printed; results/2026-12-13-drought-structure/check_redraw_heavy_<case>_<set>.txt when run through run.sh
"""

import importlib.util
import os
import sys

from pathlib import Path

import numpy as np

from scipy.special import gammaln, logsumexp
from scipy.stats import gamma, norm

os.environ["DROUGHT_SAMPLER"] = "heavy"
_spec = importlib.util.spec_from_file_location("sim", Path(__file__).resolve().parent / "simulate.py")
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)  # type: ignore[union-attr]
jm = sim.jm


def point(i: int, rng: np.random.Generator) -> tuple[dict, dict, np.ndarray, dict, dict]:
    d = jm.load()
    t = sim.truth(i, np.random.default_rng(1300 + i))
    y, _, mult = sim.make(t, d, _rng_after_truth(i))  # the outcomes of simulated set i
    nc = len(d["iso"])
    tune = jm.start_tune(d, y)
    tune["w"] = rng.uniform(0, 1, (nc, 2))
    tune["knee"] = rng.uniform(-1, 4, (nc, 2))
    grid = np.linspace(-3, 3, 241)
    b = jm.basis(grid) @ jm._ROTATE
    q: dict = {"nu_1_log__": np.array(np.log(t["nu"] - 1)), "rho_interval__": np.array(0.0), "kappa": np.array(t["kappa"])}
    nu_m = t["nu_m"] if t["nu_m"] is not None else [30.0, 30.0]
    for k, o in enumerate(jm.KINDS):
        u = np.linalg.lstsq(b, sim.curve(grid, t["curves"][k]), rcond=None)[0]
        q |= {
            f"u_{o}": u, f"beta_{o}": np.array(t["beta"][k]), f"long_{o}": np.array(t["long"][k]),
            f"a_{o}": np.zeros(nc), f"year_{o}": np.zeros(len(d["years"])),
            f"ln_s_{o}": t["s_m"][k] + t["s_sd"][k] * rng.normal(size=nc),
            f"m_sd_{o}_log__": np.array(np.log(t["m_sd"][k])), f"nu_m_1_{o}_log__": np.array(np.log(nu_m[k] - 1)),
            f"lam_{o}_log__": -np.log(rng.gamma(nu_m[k] / 2, 2 / nu_m[k], nc)),
        }  # fmt: skip
    return d, q, y, tune, {"mult": mult, "nu_m": nu_m, "m_sd": t["m_sd"]}


def _rng_after_truth(i: int) -> np.random.Generator:
    """The generator as ``simulate.run`` leaves it after ``truth``: the outcomes are then those of the simulated set."""
    rng = np.random.default_rng(1300 + i)
    sim.truth(i, rng)
    return rng


def grids(hop, p: dict, other: np.ndarray, width: np.ndarray, nu: float, t_scale: np.ndarray | None = None, n: int = 8001) -> np.ndarray:
    """Per country a fine grid that covers its conditional: wide first, then refined where the weight is above 1e-14 of its peak. The
    trimming uses the chain's own nu and, in B (``t_scale`` given), the heaviest prior on the nu_m grid (t with 1.05 degrees of freedom):
    trimmed with nu = 30 and without the prior, the first grids cut off flat likelihood tails (MDV in set 10)."""
    coarse = p["prior"][:, None] + width[:, None] * np.linspace(-10, 10, n)[None]
    lp = np.hstack([hop.density(c, p, other, nu, 0.0) for c in np.array_split(coarse, 16, axis=1)])
    if t_scale is not None:
        lp = lp - 1.025 * np.log1p(((coarse - p["prior"][:, None]) / t_scale) ** 2 / 1.05)
    keep = lp > lp.max(1, keepdims=True) - np.log(1e14)
    step = coarse[:, 1] - coarse[:, 0]
    lo = np.where(keep, coarse, np.inf).min(1) - 2 * step
    hi = np.where(keep, coarse, -np.inf).max(1) + 2 * step
    return lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, n)[None]


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    w = np.zeros_like(x)
    dx = np.diff(x, axis=1)
    w[:, :-1] += dx / 2
    w[:, 1:] += dx / 2
    return w


def reference(case: str, hop, p: dict, q: dict, o: str, other: np.ndarray, nu: float) -> dict:
    """Exact conditional of one outcome's multipliers on a fine grid per country, the other outcome held at ``other``."""
    nc = len(p["prior"])
    flat = p | {"m_sd": np.full(nc, 1e8)}  # likelihood alone (prior term vanishes)
    m_sd0 = p["m_sd0"]
    width = m_sd0 * (np.sqrt(np.exp(q[f"lam_{o}_log__"])) if case != "B" else np.full(nc, 15.0))  # B: +-150 m_sd0 (t tails)
    x = grids(hop, p, other, width, nu) if case != "B" else grids(hop, flat, other, width, nu, 3 * m_sd0)
    lik = np.hstack([hop.density(c, flat, other, nu, 0.0) for c in np.array_split(x, 16, axis=1)])
    lik[:] = np.where(np.isfinite(lik), lik, -np.inf)
    wq = np.log(trapezoid_weights(x) + 1e-300)
    if case != "B":
        lp = lik - 0.5 * ((x - p["prior"][:, None]) / p["m_sd"][:, None]) ** 2 + wq
        return {"x": x, "w": np.exp(lp - logsumexp(lp, axis=1, keepdims=True))}
    # B (v9b): m_sd0 moves too, so the mass is over a 2-D grid of (ln m_sd0, ln nu_m), coarse first, then refined where it is above
    # 1e-12 of its peak; each point's weight: priors (ln m_sd0 Normal(ln 0.7, 0.6); nu_m - 1 Gamma(2, 0.1), times nu_m for the log grid)
    # times prod_c int lik_c(x) t(x; nu_m, prior_c, m_sd0) dx
    def lp_at(v: float, sd: float) -> np.ndarray:
        zz = (x - p["prior"][:, None]) / sd
        lt = gammaln((v + 1) / 2) - gammaln(v / 2) - 0.5 * np.log(v * np.pi) - np.log(sd) - (v + 1) / 2 * np.log1p(zz**2 / v)
        return lik + lt + wq

    def mass(lnu: np.ndarray, lsd: np.ndarray) -> np.ndarray:
        out = np.array([[logsumexp(lp_at(np.exp(a), np.exp(b)), axis=1).sum() for b in lsd] for a in lnu])
        return out + norm.logpdf(lsd, np.log(0.7), 0.6)[None] + (gamma.logpdf(np.exp(lnu) - 1, 2, scale=10) + lnu)[:, None]

    lnu, lsd = np.linspace(np.log(1.0001), np.log(3000), 36), np.log(m_sd0) + np.linspace(-3.5, 3.5, 36)
    m = mass(lnu, lsd)
    on = m > m.max() - np.log(1e12)
    for name, hit in (("nu_m high", on[-1].any()), ("m_sd0 low", on[:, 0].any()), ("m_sd0 high", on[:, -1].any())):
        if hit:
            print(f"   note: coarse (m_sd0, nu_m) grid has mass above 1e-12 of its peak at its edge ({name})")
    ia, ib = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    step_a, step_b = lnu[1] - lnu[0], lsd[1] - lsd[0]
    lnu = np.linspace(max(lnu[ia[0]] - step_a, np.log(1.0001)), lnu[ia[-1]] + step_a, 36)
    lsd = np.linspace(lsd[ib[0]] - step_b, lsd[ib[-1]] + step_b, 36)
    m = mass(lnu, lsd)
    pm2 = np.exp(m - m.max())
    pm2 /= pm2.sum()
    w = np.zeros_like(x)
    for a in range(len(lnu)):
        for b in range(len(lsd)):
            if pm2[a, b] > 1e-10:
                lp = lp_at(np.exp(lnu[a]), np.exp(lsd[b]))
                w += pm2[a, b] * np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
    return {"x": x, "w": w, "nus": np.exp(lnu), "p_nu": pm2.sum(1), "sds": np.exp(lsd), "p_sd": pm2.sum(0)}


def moments(ref: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, w = ref["x"], ref["w"]
    mean = (x * w).sum(1)
    sd = np.sqrt(np.maximum((x**2 * w).sum(1) - mean**2, 1e-300))
    cdf = np.cumsum(w, axis=1)
    qs = np.stack([x[c, np.minimum(np.searchsorted(cdf[c], [0.1, 0.5, 0.9]), x.shape[1] - 1)] for c in range(len(x))])
    return mean, sd, qs


def run(case: str, i: int, iters: int) -> None:
    """One outcome at a time (``Redraw.ONLY``), the other held at its true multipliers: under the bivariate t the two outcomes are not
    independent even with rho = 0 (the other residual enters each row's weight), so the reference must use the other's actual residual."""
    rng = np.random.default_rng(42)
    d, q0, y, tune, truth = point(i, rng)
    with jm.build(d, y, tune) as model:
        hop = jm.Redraw([model.rvs_to_values[model[f"m_raw_{k}"]] for k in jm.KINDS], d, y, tune, rng=7)
    hop.SCALES = case == "B"  # C: as A, but every chain starts at prior +-15 scales, far outside the v9 grid
    nu, nc = float(1 + np.exp(q0["nu_1_log__"])), len(d["iso"])
    parts = [hop._natural(q0, k) for k in (0, 1)]
    ln_true = np.clip(np.log(truth["mult"]), -20, 20)
    for k, o in enumerate(jm.KINDS):
        q0[f"m_raw_{o}"] = hop.to_raw(ln_true[:, k], parts[k])
    burn = 1000
    for k, o in enumerate(jm.KINDS):
        hop.ONLY = k
        p = parts[k]
        other = parts[1 - k]["rest"] - parts[1 - k]["unit"] * np.exp(ln_true[:, 1 - k])[hop.idx]
        ref = reference(case, hop, p, q0, o, other, nu)
        mean, sd, exact_q = moments(ref)
        if case == "A" and i == 7:  # what the first version of this check did: other residual set to zero
            m0, _, _ = moments(reference(case, hop, p, q0, o, np.zeros(len(y)), nu))
            shift = np.abs(m0 - mean) / sd
            print(f"A set {i} {o}: reference with the other residual set to zero is off by |mean shift| / exact SD: median "
                  f"{np.median(shift):.2f}, max {shift.max():.1f}, above 0.1 in {(shift > 0.1).sum()} of {nc}")
        q = dict(q0)  # A: start at the exact medians; B: at the true multipliers (some beyond +-6 scales); C: at prior +-15 scales
        far = np.abs(ln_true[:, k] - p["prior"]) > 6 * p["m_sd"]
        if case == "A":
            q[f"m_raw_{o}"] = hop.to_raw(exact_q[:, 1], p)
        elif case == "C":
            start = p["prior"] + 15 * p["m_sd"] * np.where(np.arange(nc) % 2, 1.0, -1.0)
            q[f"m_raw_{o}"] = hop.to_raw(start, p)
            far = np.ones(nc, bool)
        print(f"   starts beyond the v9 grid (+-6 scales): {far.sum()} of {nc}" + (f" ({', '.join(np.asarray(d['iso'])[far])})" if far.sum() < 10 else ""))
        back = np.full(nc, -1)
        keep = np.zeros((iters, nc), np.float32)
        nu_m, sd0 = np.zeros(iters), np.zeros(iters)
        moves = np.zeros(nc)
        last = ln_true[:, k].copy()
        pk0 = hop._natural(q, k)
        for it in range(-burn, iters):
            q, _ = hop.step(q)
            if it >= 0:
                pk = hop._natural(q, k)
                keep[it] = now = hop.to_ln_m(q[f"m_raw_{o}"], pk)
            else:
                now = hop.to_ln_m(q[f"m_raw_{o}"], hop._natural(q, k))
                back = np.where((back < 0) & (np.abs(now - pk0["prior"]) < 6 * pk0["m_sd"]), it + burn, back)
            if it >= 0:
                moves += now != last
                last = now
                nu_m[it], sd0[it] = 1 + np.exp(q[f"nu_m_1_{o}_log__"]), np.exp(q[f"m_sd_{o}_log__"])
        ch = keep.astype(float)
        batches = ch.reshape(50, -1, nc).mean(1)
        se = batches.std(0, ddof=1) / np.sqrt(50)
        zc = (ch.mean(0) - mean) / np.maximum(se, 1e-12)
        dq = (np.quantile(ch, [0.1, 0.5, 0.9], axis=0).T - exact_q) / sd[:, None]
        worst = int(np.argmax(np.abs(zc)))
        rate = moves / iters
        cell = 0.1 * p["m_sd"]  # the redraw's cell width in ln m (A; in B it changes with lam)
        print(
            f"{case} set {i} {o}: mean error in MC SE: |z| max {np.abs(zc).max():.2f} ({d['iso'][worst]}), "
            f"|z|>3 in {(np.abs(zc) > 3).sum()} of {nc} (about {nc * 0.0027:.1f} expected by chance); "
            f"quantile error 10/50/90 in exact SD: worst {np.abs(dq).max(0).round(3)}, median {np.median(np.abs(dq), 0).round(3)}; "
            f"exact SD {sd.min():.3g} to {sd.max():.3g}; move rate median {np.median(rate):.2f}, below 0.05 in {(rate < 0.05).sum()}"
        )
        for c in np.flatnonzero(np.abs(zc) > 3):
            print(f"   {d['iso'][c]}: z {zc[c]:.2f}, move rate {rate[c]:.3f}, exact SD {sd[c]:.3g}, cell width {cell[c]:.3g}")
        bad = np.abs(zc) > 3
        if case == "C":
            print(f"   back inside +-6 scales during the {burn} burn-in steps: {(back >= 0).sum()} of {nc}; steps needed: median "
                  f"{np.median(back[back >= 0]):.0f}, max {back.max():.0f}")
        if case == "A":
            ratio = cell / sd
            print(f"   cell width / exact SD: median {np.median(ratio):.2f}; in the {bad.sum()} countries with |z|>3: median "
                  f"{np.median(ratio[bad]) if bad.any() else np.nan:.2f}; |z|>3 among countries with ratio < 1: "
                  f"{(bad & (ratio < 1)).sum()} of {(ratio < 1).sum()}")
        if case == "B":
            for name, chain, grid_, pw in (("nu_m", nu_m, ref["nus"], ref["p_nu"]), ("m_sd0", sd0, ref["sds"], ref["p_sd"])):
                ex = np.interp([0.1, 0.5, 0.9], np.cumsum(pw) - pw / 2, grid_)
                bq = chain.reshape(50, -1)
                se_q = np.quantile(bq, [0.1, 0.5, 0.9], axis=1).std(1) / np.sqrt(50)
                tv = truth["nu_m"][k] if name == "nu_m" else truth["m_sd"][k]
                print(f"   {name} 10/50/90: chain {np.quantile(chain, [0.1, 0.5, 0.9]).round(3)} (MC se about {se_q.round(3)}), "
                      f"exact {ex.round(3)}, true {tv:.3f}")
        sys.stdout.flush()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
