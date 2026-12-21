"""
v11c exact check of the CURVE move (joint_model_corr3.Redraw). The move runs alone (v11b's moves off), everything it holds fixed at a point of
simulated set <set>. In each case it may change one direction only, so its target is a one-dimensional density that is computed here by
quadrature with separate code (per country ln m_area, and for the WIDE countries ln s_area: a wide first pass finds the mass, then 2,001 x 61 even points):
    U<j>  the j-th rotated step of the area curve            D1 ln m_sd_area    D2 r_m's coordinate    D3 beta_area (aridity)
    B     the bend move: ln bend with every step scaled by its prior SD (the density along that orbit carries the Jacobian)
    P     no data on the multipliers (curve part 0), v11b's moves on as well: bend, u, spreads, r_m, beta_area must follow their priors.
Also compared: each country's mean ln m_area (all cases but P) and mean ln s_area (WIDE countries, picked at random).
Usage: ``pixi run python -I experiments/drought_structure/check_redraw_corr3.py <case> <set> <iterations> [chain number, P only]``
"""

import importlib.util
import sys
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


chk = _load("check_redraw_corr2")  # its ``point`` (a point of the parameter space with simulated data); v11b's checks are not run
jm = _load("joint_model_corr3")
chk.jm = chk.sim.jm = jm
NU = jm.NU
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # case P only: several chains, pooled by read_prior_corr3.py


def reference(hop, ctx: dict, path, ts: np.ndarray, s_now: np.ndarray) -> dict:
    """ln density at path(t) (theta, ln Jacobian) for every t, with ln m (and ln s) integrated out; means of ln m and ln s given t."""
    nc, last = len(hop.first), hop.last
    g = np.sinh(np.linspace(-np.arcsinh(180.0), np.arcsinh(180.0), 1201)) / 3
    wide = set(hop.wide.tolist())
    nu, rho, v = ctx["nu"], ctx["rho"], ctx["v"]

    def one(t: float) -> tuple[float, np.ndarray, np.ndarray]:
        th, jac = path(t)
        bend2, r = np.exp(2 * th[NU]), jm.R_LO + (jm.R_HI - jm.R_LO) / (1 + np.exp(-th[NU + 2]))
        sa, sy = np.exp(th[NU + 1]), ctx["sy"]
        curve = ctx["basis"] @ th[:NU]
        prior = sum(-0.5 * u**2 / (bend2 + w) - 0.5 * np.log(bend2 + w) for u, w in zip(th[:NU], jm._VAR, strict=True))
        prior += -0.5 * ((th[NU] - np.log(0.03)) / 0.8) ** 2 - 0.5 * ((th[NU + 1] - np.log(0.7)) / 0.6) ** 2
        prior += np.log(1 / (1 + np.exp(-th[NU + 2]))) + np.log(1 / (1 + np.exp(th[NU + 2]))) - 2 * (th[NU + 3] ** 2 + th[NU + 4] ** 2)
        total, mm, ms = prior + jac, np.zeros(nc), np.zeros(nc)
        for c in range(nc):
            sl = slice(hop.first[c], last[c])
            n = last[c] - hop.first[c]
            mu = hop.cov[c] @ th[NU + 3 :]
            zy = ctx["e_y"][c] / sy
            loc, sc = mu + r * sa * zy, sa * np.sqrt((1 - r**2) * (v + zy**2) / (v + 1))
            o = ctx["other"][sl, None]

            def table(x: np.ndarray, ss: np.ndarray) -> np.ndarray:
                za = (x - mu) / sa
                lp = -(v + 2) / 2 * np.log1p((za**2 - 2 * r * za * zy + zy**2) / (1 - r**2) / v) - np.log(sa) - 0.5 * np.log(1 - r**2) + np.log(np.gradient(x))
                ra = ctx["rest"][sl, None] - curve[sl, None] * np.exp(np.minimum(x, 50.0))
                out = np.empty((len(ss), len(x)))
                for j, s in enumerate(ss):
                    e = ra * np.exp(-s)
                    out[j] = lp - (nu + 2) / 2 * np.log1p((e**2 - 2 * rho * e * o + o**2) / (1 - rho**2) / nu).sum(0) - n * s - 0.5 * ((s - ctx["s_m"]) / ctx["s_sd"]) ** 2
                return out

            # first pass: where the mass is (peaks at least half hit by a 1,201-point sinh grid); second pass: even, fine grids over that range
            x, ss = loc + sc * g, hop.s_mid[c] + np.linspace(-4, 4, 81) if c in wide else s_now[c : c + 1]
            on = (w0 := table(x, ss)) > w0.max() - 30
            ix, js = np.flatnonzero(on.any(0)), np.flatnonzero(on.any(1))
            x = np.linspace(x[max(ix[0] - 2, 0)], x[min(ix[-1] + 2, len(x) - 1)], 2001)
            if c in wide:
                ss = np.linspace(ss[max(js[0] - 1, 0)], ss[min(js[-1] + 1, 80)], 61)
            out = table(x, ss)
            z = logsumexp(out)
            w = np.exp(out - z)
            total += z
            mm[c], ms[c] = (w.sum(0) * x).sum(), (w.sum(1) * ss).sum()
        return float(total), mm, ms

    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(one, ts))
    return {"lp": np.array([a for a, _, _ in res]), "m": np.array([b for _, b, _ in res]), "s": np.array([c for _, _, c in res])}


def z_of(ch: np.ndarray, exact: np.ndarray, batches: int = 40) -> np.ndarray:
    b = ch[: len(ch) // batches * batches].reshape(batches, -1, ch.shape[1]).mean(1)
    return (ch.mean(0) - exact) / np.maximum(b.std(0, ddof=1) / np.sqrt(batches), 1e-12)


def run(case: str, i: int, iters: int) -> None:
    rng = np.random.default_rng(42)
    d, q, y, tune, ln_true = chk.point(i, rng, 8.0)
    nc = len(d["iso"])
    q |= {"bend_area_log__": np.array(np.log(0.02)), "s_m_area": np.array(q["ln_s_area"].mean()), "s_sd_area_log__": np.array(np.log(0.6))}
    tune["info"], tune["s"] = 10 ** rng.uniform(-2, 3, (nc, 2)), np.ones(2)
    tune["wide"] = rng.uniform(size=nc) < 0.15
    tune["ln_s"] = np.column_stack([q["ln_s_area"] + 0.05 * rng.normal(size=nc), np.full(nc, 0.15)])
    tune["curve_cov"] = np.diag(np.r_[np.full(NU, 0.003**2), np.full(5, 0.3**2)])
    with jm.build(d, y, tune) as model:
        hop = jm.Redraw([model.rvs_to_values[model[f"m_raw_{k}"]] for k in jm.KINDS], d, y, tune, rng=11)
    hop.OLD = case == "P"
    if case == "P":  # jump scales of the size of the prior, as a pilot run without any signal would give
        hop.WALKS, hop.BENDS = 10, 4
        hop.base_cov = 0.2 * np.diag(np.r_[0.03**2 + jm._VAR, 0.8**2, 0.6**2, 2.0**2, 0.25, 0.25])
        hop.rng = np.random.default_rng(100 + SEED)
        hop.bases = [(b * 0, lag * 0) for b, lag in hop.bases]
    else:
        hop.WALKS, hop.BENDS = (0, 3) if case == "B" else (3, 0)
        j = {"B": NU}.get(case, int(case[1:] or 0) + (NU if case[0] == "D" else 0))
        hop.dims = np.array([j])
    hop.reset()
    parts = [hop._natural(q, k) for k in (0, 1)]
    for k, o in enumerate(jm.KINDS):
        q[f"m_raw_{o}"] = hop.to_raw(np.clip(ln_true[:, k], parts[k]["prior"] - 3, parts[k]["prior"] + 6), parts[k])
    nu, rho = float(1 + np.exp(q["nu_1_log__"])), chk.RHO
    ctx = hop.context(q, hop.to_ln_m(q["m_raw_yield"], parts[1]), nu, rho)
    v0 = hop.curve_theta(q)

    def path(t: float) -> tuple[np.ndarray, float]:
        th = v0.copy()
        th[j] = v0[j] + t
        if case != "B":
            return th, 0.0
        ratio = np.sqrt((np.exp(2 * th[NU]) + jm._VAR) / (np.exp(2 * v0[NU]) + jm._VAR))
        th[:NU] = v0[:NU] * ratio
        return th, float(np.log(ratio).sum())

    th_ch, m_ch, s_ch, stats = [], [], [], []
    start = time.time()
    for it in range(-600, iters):
        if it == 0:
            hop.stop_tuning()
        q, st = hop.step(q)
        if it >= 0:
            th_ch.append(hop.curve_theta(q))
            m_ch.append(hop.to_ln_m(q["m_raw_area"], hop._natural(q, 0)))
            s_ch.append(q["ln_s_area"].copy())
            stats.append([st[0]["curve_moved"], st[0]["bend_moved"]])
    th_ = np.array(th_ch)
    if case == "P":
        np.save(HERE.parents[1] / "results/2026-12-13-drought-structure/check_corr3" / f"P_{i}_{SEED}.npy", th_)
    print(f"case {case}, set {i}, {iters} iterations after 600, {len(hop.wide)} wide countries; accepted walk {np.mean(stats, 0)[0]:.2f} bend {np.mean(stats, 0)[1]:.2f}; {time.time() - start:.0f} s")
    at = [0.05, 0.25, 0.5, 0.75, 0.95]
    if case == "P":
        mc = np.random.default_rng(3)
        n = 400_000
        r_ = mc.uniform(jm.R_LO, jm.R_HI, n)
        lb = mc.normal(np.log(0.03), 0.8, n)
        exact = {"ln bend": (lb, th_[:, NU]), "ln m_sd_area": (mc.normal(np.log(0.7), 0.6, n), th_[:, NU + 1]),
                 "r_m": (r_, jm.R_LO + (jm.R_HI - jm.R_LO) / (1 + np.exp(-th_[:, NU + 2]))), "beta_area 1": (mc.normal(0, 0.5, n), th_[:, NU + 3]), "beta_area 2": (mc.normal(0, 0.5, n), th_[:, NU + 4])}  # fmt: skip
        for k in (0, NU // 2, NU - 1):
            exact[f"u_area {k}"] = (mc.normal(size=n) * np.sqrt(np.exp(2 * lb) + jm._VAR[k]), th_[:, k])
        for name, (e, c) in exact.items():
            se = np.quantile(c[: len(c) // 40 * 40].reshape(40, -1), at, axis=1).std(1, ddof=1) / np.sqrt(40)
            dq = np.quantile(c, at) - np.quantile(e, at)
            print(f"   {name}: ESS {float(jm.convergence(c[: len(c) // 4 * 4, None])[1][0]):.0f}; 5/25/50/75/95 chain {np.quantile(c, at).round(4)}, exact {np.quantile(e, at).round(4)}, difference in MC se {(dq / se).round(1)}")
        return
    got = th_[:, j] - v0[j]
    wide_t = max(got.max() - got.min(), 1e-6)
    ts = np.linspace(got.min() - 0.15 * wide_t, got.max() + 0.15 * wide_t, 61)
    ref = reference(hop, ctx, path, ts, np.array(ctx_s(q, s_ch)))
    w = np.exp(ref["lp"] - ref["lp"].max())
    w /= w.sum()
    cum = np.cumsum(w) - w / 2
    se = np.quantile(got[: len(got) // 40 * 40].reshape(40, -1), at, axis=1).std(1, ddof=1) / np.sqrt(40)
    ex = np.interp(at, cum, ts)
    print(f"   ESS {float(jm.convergence(got[: len(got) // 4 * 4, None])[1][0]):.0f}; weight at the ends of the reference grid {w[0]:.1e} {w[-1]:.1e}")
    print(f"   5/25/50/75/95: chain {np.quantile(got, at).round(5)}, exact {ex.round(5)}, difference in MC se {((np.quantile(got, at) - ex) / se).round(1)}")
    zm = z_of(np.array(m_ch), w @ ref["m"])
    zs = z_of(np.array(s_ch)[:, hop.wide], (w @ ref["s"])[hop.wide])
    print(f"   mean ln m_area, {nc} countries: |z| max {np.abs(zm).max():.2f}, above 3 in {(np.abs(zm) > 3).sum()}; mean ln s_area, {len(zs)} wide: |z| max {np.abs(zs).max():.2f}, above 3 in {(np.abs(zs) > 3).sum()}")

    for j_, c in [(j_, c) for j_, c in enumerate(hop.wide) if abs(zs[j_]) > 3] + [(None, c) for c in np.flatnonzero(np.abs(zm) > 3)]:
        a, b = (np.array(s_ch)[:, c], (w @ ref["s"])[c]) if j_ is not None else (np.array(m_ch)[:, c], (w @ ref["m"])[c])
        print(f"      {d['iso'][c]} {'ln s' if j_ is not None else 'ln m'}: chain {a.mean():.4f} exact {b:.4f}, chain SD {a.std():.4f}")


def ctx_s(q: dict, s_ch: list) -> np.ndarray:
    """Noise levels of the countries that are not WIDE never move in this block."""
    return s_ch[0]


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
