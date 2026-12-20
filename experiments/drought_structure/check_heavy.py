"""
v9b exact check of the scale step (``Redraw.scale_step``): for fixed country effects e = ln m - cov @ beta, the chain of
(m_sd0, nu_m, lam) must leave p(m_sd0, nu_m | e) = prior(m_sd0) prior(nu_m) prod_c t(e_c; nu_m, 0, m_sd0) unchanged, computed here
by quadrature on a 2-D grid (lam integrated out exactly), and lam_c given them InvGamma((nu_m + 1) / 2, (nu_m + (e_c / m_sd0)^2) / 2).
Cases: Normal effects, t(3) effects, the real-data shape (most near 0, a few far out), and a very heavy case (t(1.5)).
Usage: ``pixi run python -I experiments/drought_structure/check_heavy.py``
"""

import importlib.util

from pathlib import Path

import numpy as np

from scipy.stats import gamma, invgamma, norm
from scipy.stats import t as student

spec = importlib.util.spec_from_file_location("jm", Path(__file__).resolve().parent / "joint_model_heavy.py")
jm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jm)  # type: ignore[union-attr]

rng = np.random.default_rng(5)
cases = {
    "normal": 0.7 * rng.normal(size=173),
    "t3": 1.2 * rng.standard_t(3, 173),
    "real shape": np.r_[rng.normal(0, 0.3, 167), [2.0, 2.2, 2.4, 2.6, 2.9, 3.1]],
    "t1.5": 0.5 * rng.standard_t(1.5, 173),
}
nus = np.exp(np.linspace(np.log(1.001), np.log(400), 400))
sds = np.exp(np.linspace(np.log(0.02), np.log(5), 400))
for name, e in cases.items():
    # mass per grid point of (ln m_sd0, ln nu_m): both grids even in the log, so the weight is density x m_sd0 x nu_m
    lp = np.array([student.logpdf(e[:, None], v, scale=sds[None]).sum(0) for v in nus])  # nu x sd
    lp += norm.logpdf(np.log(sds), np.log(0.7), 0.6)[None] + (gamma.logpdf(nus - 1, 2, scale=10) + np.log(nus))[:, None]
    w = np.exp(lp - lp.max())
    w /= w.sum()
    edge = w[[0, -1]].sum() + w[:, [0, -1]].sum()
    cdf_nu, cdf_sd = np.cumsum(w.sum(1)) - w.sum(1) / 2, np.cumsum(w.sum(0)) - w.sum(0) / 2  # mass at the grid points themselves
    ex_nu, ex_sd = np.interp([0.1, 0.5, 0.9], cdf_nu, nus), np.interp([0.1, 0.5, 0.9], cdf_sd, sds)
    # exact P(lam < 1) for the country with the largest |e|, mixed over (m_sd0, nu_m) (its mean can be infinite)
    j = int(np.argmax(np.abs(e)))
    a = (nus[:, None] + 1) / 2
    b = (nus[:, None] + e[j] ** 2 / sds[None] ** 2) / 2
    ex_lam = (w * invgamma.cdf(1.0, a, scale=b)).sum()
    s, t, draws, acc = np.log(0.7), np.log(4.0), [], []
    for i in range(62000):
        lam, s, t, mv = jm.Redraw.scale_step(e, s, t, rng)
        acc += mv
        if i >= 2000:
            draws.append((1 + np.exp(t), np.exp(s), lam[j]))
    d = np.array(draws)
    out = []
    for col, ex in ((0, ex_nu), (1, ex_sd)):
        bq = d[:, col].reshape(50, -1)
        se = np.quantile(bq, [0.1, 0.5, 0.9], axis=1).std(1) / np.sqrt(50)
        out.append(f"chain {np.quantile(d[:, col], [0.1, 0.5, 0.9]).round(3)} (MC se {se.round(3)}), exact {ex.round(3)}")
    below = d[:, 2] < 1
    se_lam = below.reshape(50, -1).mean(1).std(ddof=1) / np.sqrt(50)
    print(f"{name:10s} nu_m 10/50/90: {out[0]}")
    print(f"{'':10s} m_sd0 10/50/90: {out[1]}")
    print(f"{'':10s} P(lam < 1) for the farthest country: chain {below.mean():.4f} (MC se {se_lam:.4f}), exact {ex_lam:.4f}; "
          f"acceptance {np.mean(acc):.2f}; grid-edge mass {edge:.1e}")
