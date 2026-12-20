"""
v10 exact check of the shared-multiplier redraw (``joint_model_shared.Redraw``), before any v10 simulated set (coordinator, 16 Dec). All
parameters except the multipliers (and their scales in B and F) are held at the true values of a simulated set with one true multiplier
per country (``DROUGHT_SAMPLER=shared``); the redraw is then the whole chain, and its draws must follow the exact conditional, computed
here by quadrature. The density now scores both outcomes of each row at once (bivariate t), so nothing is held at its truth any more.
    A  scales held fixed (``Redraw.SCALES = False``), lam drawn once from InvGamma(nu_m / 2, nu_m / 2); reference: per country,
       likelihood x Normal(prior, m_sd0 sqrt(lam)) on a fine grid. Chains start at the exact medians.
    B  the full block (multipliers, m_sd0 and nu_m by v9b's scale_step, lam); reference: 2-D (ln nu_m, ln m_sd0) mass, as in v9b's check,
       each country's marginal mixed over it. Chains start at the true multipliers.
    C  as A, chains start at prior +-15 scales (outside the grid).
    F  the placebo's form: m_sd0 and nu_m fixed (``fixed``), lam drawn each step; reference: likelihood x t(nu_m, prior, m_sd0).
rho is set to 0.3 here (v9b's check used 0): the redraw now carries rho itself, so it is checked with rho away from 0. The sampler's
coordinates (w, knee) are drawn at random per country, since they must not matter. Scored as in v9b's check: per country, chain mean minus
exact mean in Monte Carlo standard errors (batch means) and the 10/50/90% quantiles in exact SD; B also the nu_m and m_sd0 quantiles.
Usage: ``pixi run python -I experiments/drought_structure/check_redraw_shared.py <A|B|C|F> <set> <iterations> [nu_m fixed, F only]``
First run (16 Dec): C and F stuck one country at NaN: a start (C) or a Cauchy proposal (F, heavy fixed tail) beyond what the sampler's
coordinate can hold (second run: the same at the low end, ln m -1890); fixed in the redraw (``Redraw.TOP``, both ends), C's starts
now stay inside it.
"""

import importlib.util
import os
import sys

from pathlib import Path

import numpy as np

from scipy.special import gammaln, logsumexp
from scipy.stats import gamma, norm

os.environ["DROUGHT_SAMPLER"] = "shared"
_spec = importlib.util.spec_from_file_location("sim", Path(__file__).resolve().parent / "simulate.py")
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)  # type: ignore[union-attr]
jm = sim.jm
RHO = 0.3


def _rng_after_truth(i: int) -> np.random.Generator:
    rng = np.random.default_rng(1300 + i)
    sim.truth(i, rng)
    return rng


def point(i: int, rng: np.random.Generator) -> tuple[dict, dict, np.ndarray, dict, dict]:
    d = jm.load()
    t = sim.truth(i, np.random.default_rng(1300 + i))
    y, _, mult = sim.make(t, d, _rng_after_truth(i))
    nc = len(d["iso"])
    tune = jm.start_tune(d, y)
    tune["w"] = rng.uniform(0, 1, nc)
    tune["knee"] = rng.uniform(-1, 4, nc)
    grid = np.linspace(-3, 3, 241)
    b = jm.basis(grid) @ jm._ROTATE
    nu_m = t["nu_m"][0] if t["nu_m"] is not None else 30.0
    q: dict = {
        "nu_1_log__": np.array(np.log(t["nu"] - 1)), "rho_interval__": np.array(np.log((RHO + 0.95) / (0.95 - RHO))),
        "kappa": np.array(t["kappa"]), "beta_m": np.array(t["beta"][0]),
        "m_sd_log__": np.array(np.log(t["m_sd"][0])), "nu_m_1_log__": np.array(np.log(nu_m - 1)),
        "lam_log__": -np.log(rng.gamma(nu_m / 2, 2 / nu_m, nc)),
    }  # fmt: skip
    for k, o in enumerate(jm.KINDS):
        q |= {
            f"u_{o}": np.linalg.lstsq(b, sim.curve(grid, t["curves"][k]), rcond=None)[0], f"long_{o}": np.array(t["long"][k]),
            f"a_{o}": np.zeros(nc), f"year_{o}": np.zeros(len(d["years"])), f"ln_s_{o}": t["s_m"][k] + t["s_sd"][k] * rng.normal(size=nc),
        }  # fmt: skip
    return d, q, y, tune, {"mult": mult[:, 0], "nu_m": nu_m, "m_sd": t["m_sd"][0]}


def grids(hop, p: dict, width: np.ndarray, nu: float, t_scale: np.ndarray | float | None = None, n: int = 8001) -> np.ndarray:
    """Per country a grid that covers its conditional: wide first, then refined where the weight is above 1e-14 of its peak; with
    ``t_scale`` the heaviest prior on the nu_m grid (t, 1.05 degrees of freedom) is used for the trimming (B)."""
    coarse = p["prior"][:, None] + width[:, None] * np.linspace(-10, 10, n)[None]
    lp = np.hstack([hop.density(c, p, nu, RHO) for c in np.array_split(coarse, 16, axis=1)])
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


def t_log(x: np.ndarray, prior: np.ndarray, v: float, sd: float) -> np.ndarray:
    zz = (x - prior[:, None]) / sd
    return gammaln((v + 1) / 2) - gammaln(v / 2) - 0.5 * np.log(v * np.pi) - np.log(sd) - (v + 1) / 2 * np.log1p(zz**2 / v)


def reference(case: str, hop, p: dict, q: dict, nu: float, fixed: dict) -> dict:
    nc = len(p["prior"])
    flat = p | {"m_sd": np.full(nc, 1e8)}  # likelihood alone
    m_sd0 = p["m_sd0"]
    if case in ("A", "C"):
        x = grids(hop, p, p["m_sd"], nu)
    elif case == "F":
        x = grids(hop, flat, np.full(nc, 15.0 * fixed["m_sd"]), nu, 3 * fixed["m_sd"])
    else:
        x = grids(hop, flat, np.full(nc, 15.0 * m_sd0), nu, 3 * m_sd0)
    lik = np.hstack([hop.density(c, flat, nu, RHO) for c in np.array_split(x, 16, axis=1)])
    lik[:] = np.where(np.isfinite(lik), lik, -np.inf)
    wq = np.log(trapezoid_weights(x) + 1e-300)
    if case in ("A", "C"):
        lp = lik - 0.5 * ((x - p["prior"][:, None]) / p["m_sd"][:, None]) ** 2 + wq
        return {"x": x, "w": np.exp(lp - logsumexp(lp, axis=1, keepdims=True))}
    if case == "F":
        lp = lik + t_log(x, p["prior"], fixed["nu_m"], fixed["m_sd"]) + wq
        return {"x": x, "w": np.exp(lp - logsumexp(lp, axis=1, keepdims=True))}

    def mass(lnu: np.ndarray, lsd: np.ndarray) -> np.ndarray:
        out = np.array([[logsumexp(lik + t_log(x, p["prior"], np.exp(a), np.exp(b)) + wq, axis=1).sum() for b in lsd] for a in lnu])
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
                lp = lik + t_log(x, p["prior"], np.exp(lnu[a]), np.exp(lsd[b])) + wq
                w += pm2[a, b] * np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
    return {"x": x, "w": w, "nus": np.exp(lnu), "p_nu": pm2.sum(1), "sds": np.exp(lsd), "p_sd": pm2.sum(0)}


def moments(ref: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, w = ref["x"], ref["w"]
    mean = (x * w).sum(1)
    sd = np.sqrt(np.maximum((x**2 * w).sum(1) - mean**2, 1e-300))
    cdf = np.cumsum(w, axis=1)
    qs = np.stack([x[c, np.minimum(np.searchsorted(cdf[c], [0.1, 0.5, 0.9]), x.shape[1] - 1)] for c in range(len(x))])
    return mean, sd, qs


def run(case: str, i: int, iters: int, nu_fixed: float | None = None) -> None:
    rng = np.random.default_rng(42)
    d, q0, y, tune, truth = point(i, rng)
    fixed = {"m_sd": truth["m_sd"], "nu_m": truth["nu_m"] if nu_fixed is None else nu_fixed}
    if case == "F":
        q0["nu_m_1_log__"] = np.array(np.log(fixed["nu_m"] - 1))
        q0["lam_log__"] = -np.log(rng.gamma(fixed["nu_m"] / 2, 2 / fixed["nu_m"], len(d["iso"])))
    with jm.build(d, y, tune) as model:
        hop = jm.Redraw([model.rvs_to_values[model["m_raw"]]], d, y, tune, fixed=fixed if case == "F" else None, rng=7)
    hop.SCALES = case in ("B", "F")
    nu, nc = float(1 + np.exp(q0["nu_1_log__"])), len(d["iso"])
    p = hop._natural(q0)
    ln_true = np.clip(np.log(truth["mult"]), -20, 20)
    ref = reference(case, hop, p, q0, nu, fixed)
    mean, sd, exact_q = moments(ref)
    q = dict(q0)
    if case == "A":
        q["m_raw"] = hop.to_raw(exact_q[:, 1], p)
    elif case == "C":
        start = p["prior"] + 15 * p["m_sd"] * np.where(np.arange(nc) % 2, 1.0, -1.0)
        q["m_raw"] = hop.to_raw(np.clip(start, -600 - p["size"] + p["knee"], 600 - p["size"] + p["knee"]), p)  # within Redraw.TOP
    else:
        q["m_raw"] = hop.to_raw(ln_true, p)
    burn = 1000
    back = np.full(nc, -1)
    keep = np.zeros((iters, nc), np.float32)
    nu_m, sd0 = np.zeros(iters), np.zeros(iters)
    moves = np.zeros(nc)
    last = ln_true.copy()
    for it in range(-burn, iters):
        q, _ = hop.step(q)
        pk = hop._natural(q)
        now = hop.to_ln_m(q["m_raw"], pk)
        if it < 0:
            back = np.where((back < 0) & (np.abs(now - p["prior"]) < 6 * p["m_sd"]), it + burn, back)
            continue
        keep[it] = now
        moves += now != last
        last = now
        nu_m[it], sd0[it] = 1 + np.exp(q["nu_m_1_log__"]), np.exp(q["m_sd_log__"])
    ch = keep.astype(float)
    batches = ch.reshape(50, -1, nc).mean(1)
    se = batches.std(0, ddof=1) / np.sqrt(50)
    zc = (ch.mean(0) - mean) / np.maximum(se, 1e-12)
    dq = (np.quantile(ch, [0.1, 0.5, 0.9], axis=0).T - exact_q) / sd[:, None]
    worst = int(np.argmax(np.abs(zc)))
    rate = moves / iters
    print(
        f"{case} set {i} shared multiplier (rho {RHO}): mean error in MC SE: |z| max {np.abs(zc).max():.2f} ({d['iso'][worst]}), "
        f"|z|>3 in {(np.abs(zc) > 3).sum()} of {nc} (about {nc * 0.0027:.1f} expected by chance); "
        f"quantile error 10/50/90 in exact SD: worst {np.abs(dq).max(0).round(3)}, median {np.median(np.abs(dq), 0).round(3)}; "
        f"exact SD {sd.min():.3g} to {sd.max():.3g}; move rate median {np.median(rate):.2f}, min {rate.min():.2f}, below 0.05 in {(rate < 0.05).sum()}"
    )
    if case == "F":
        print(f"   F: spread {fixed['m_sd']:.3f} and nu_m {fixed['nu_m']:.2f} fixed; with nu_m <= 2 the t prior has no variance, so the mean score "
              f"(|z|) is not valid for prior-dominated countries and the quantile errors are the test")
    for c in np.flatnonzero(np.abs(zc) > 3):
        print(f"   {d['iso'][c]}: z {zc[c]:.2f}, move rate {rate[c]:.3f}, exact SD {sd[c]:.3g}, quantile errors {dq[c].round(3)}")
    if case == "C":
        print(f"   back inside +-6 scales during the {burn} burn-in steps: {(back >= 0).sum()} of {nc}; steps needed: median "
              f"{np.median(back[back >= 0]):.0f}, max {back.max():.0f}")
    if case == "B":
        for name, chain, grid_, pw, tv in (("nu_m", nu_m, ref["nus"], ref["p_nu"], truth["nu_m"]), ("m_sd0", sd0, ref["sds"], ref["p_sd"], truth["m_sd"])):
            ex = np.interp([0.1, 0.5, 0.9], np.cumsum(pw) - pw / 2, grid_)
            se_q = np.quantile(chain.reshape(50, -1), [0.1, 0.5, 0.9], axis=1).std(1) / np.sqrt(50)
            print(f"   {name} 10/50/90: chain {np.quantile(chain, [0.1, 0.5, 0.9]).round(3)} (MC se about {se_q.round(3)}), "
                  f"exact {ex.round(3)}, true {tv:.3f}")
    sys.stdout.flush()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else None)
