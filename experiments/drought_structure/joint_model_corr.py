"""
v11 (17 Dec, Jan: "Go with that change you propose for drought"): separate area and yield multipliers per country, linked by a learned
correlation. Everything else is as in v9b (joint_model_heavy.py), whose pieces are reused unchanged.

    g_k = m_k[c] * f_k(x_k) + (long_k + longirr_k * irr_z[c]) * D[c,t]                      (as v9b: one multiplier per outcome)
    (ln m_area[c], ln m_yield[c]) ~ bivariate t(nu_m, (cov @ beta_area, cov @ beta_yield), scales (m_sd_area, m_sd_yield), correlation r_m)
written as bivariate Normal with covariance lam[c] * S (S from the two spreads and r_m) and one lam[c] ~ InvGamma(nu_m / 2, nu_m / 2) per
country. Priors: each spread LogNormal(ln 0.7, 0.6) as before, nu_m - 1 ~ Gamma(2, 0.1) as before, r_m ~ Uniform(-0.99, 0.99).
Why: v10 (one multiplier) was rejected on real data by the shared-responder check for both outcomes (p 0.003), and in simulations with
separate truths it put severe losses at 0.75 of the truth. v9b (independent multipliers) did not converge on real data. With r_m, area
borrows strength from yield as far as the data say the two go together (r_m near 1 is v10 with two spreads; r_m = 0 is v9b).
Why t and one lam per country: in every fit so far a few countries respond far more strongly than the rest (Morocco, Lesotho, Eswatini);
under a Normal they set the spreads for all (v8's failure). One lam makes a country unusual in both outcomes together (in line with the
shared-responder check failing in both) and keeps the tail at one parameter, which in v9b and v10 came from its prior anyway; it also
keeps the collapsed scale step exact (the bivariate t has a closed form, two separate tails would not).

How v11 avoids v9b's failure. v9b's area spread mixed badly where area carries little signal (m_sd_area r-hat 1.04-1.15, ESS 20-93): the
barely informed area multipliers and their spread can only move together in small steps when each is drawn given the other (posterior
correlation of m_sd with the multipliers' spread +0.63 to +0.86). v11 adds, after the usual steps, a move of each spread *together with*
the multipliers it governs (partly non-centred, ``spread_move``): ln m_sd_k += d and every country's effect e_k[c] = ln m_k[c] - cov @ beta_k
is scaled by exp((1 - w_k[c]) d), where w_k[c] (from the pilot run, as in v9b's coordinates) is the share of the country's multiplier that
its own data fix. A barely informed country (w near 0) moves with its spread, so the likelihood hardly changes and the move is accepted
with large steps: exactly the direction that did not mix. A strongly informed country (w near 1, Morocco) stays where its data put it, so
it does not block the move (v8's joint spread move scaled every country alike and failed at r-hat 1.33 for that reason). The move is
Metropolis with the Jacobian exp(d * sum(1 - w_k)), so the posterior is unchanged (checked exactly in check_redraw_corr.py).

Sampler, per iteration: NUTS on everything else; then (``Redraw``) each outcome's multipliers from their conditional given the other
outcome's (v9b's grid / fine grid / Cauchy mixture proposal, with the conditional Normal prior given lam); then (m_sd_area, m_sd_yield,
r_m, nu_m) by random-walk Metropolis with lam integrated out (bivariate t), lam from its exact conditional InvGamma((nu_m + 2) / 2,
(nu_m + Q) / 2), Q the Mahalanobis distance of the country's two effects; then the spread moves above.
Placebo (as v10's fix 2): ``fixed = {"m_sd_area", "m_sd_yield", "r_m", "nu_m"}`` at the main fit's posterior medians (not its full
posterior); lam is still drawn. No-drought fit: the multiplier block does not enter the density and is left out (exact), as in v10.
Bound kept from v10: |ln m + size - knee| <= 700, the most the sampler's coordinate can hold.
"""

import importlib.util

from pathlib import Path

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from pymc.step_methods.compound import BlockedStep, StepMethodState
from scipy.special import gammaln

_spec = importlib.util.spec_from_file_location("joint_model_heavy", Path(__file__).resolve().parent / "joint_model_heavy.py")
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)  # type: ignore[union-attr]

PANEL, YEARS, KNOTS, SAMPLE, LOW_RANK, KINDS = _h.PANEL, _h.YEARS, _h.KNOTS, _h.SAMPLE, _h.LOW_RANK, _h.KINDS
_VAR, _ROTATE = _h._VAR, _h._ROTATE
basis, load, design, level_weights, response, convergence = _h.basis, _h.load, _h.design, _h.level_weights, _h.response, _h.convergence
_unconstrained, curvature, metric, _gram, effects, loglik = _h._unconstrained, _h.curvature, _h.metric, _h._gram, _h.effects, _h.loglik
start_tune, pilot = _h.start_tune, _h.pilot

R_LO, R_HI = -0.99, 0.99
SD_PRIOR = (np.log(0.7), 0.6)
FIXED = ("m_sd_area", "m_sd_yield", "r_m", "nu_m")


def has_curves(data: dict) -> bool:
    return bool(np.any(data["x"] != 0))


def build(data: dict, y: np.ndarray | None = None, tune: dict | None = None, heavy: bool = True, fixed: dict | None = None) -> pm.Model:
    """v9b's model with the two multipliers correlated (module docstring). ``tune`` only changes coordinates; ``fixed`` see FIXED."""
    y = data["y"] if y is None else y
    idx, yidx, cov, nc, ny = data["idx"], data["yidx"], data["cov"], len(data["iso"]), len(data["years"])
    bases, dry = design(data["x"])
    curves = has_curves(data)
    tune = start_tune(data, y) if tune is None else tune
    with pm.Model() as model:
        nu = pm.Deterministic("nu", 1.0 + pm.Gamma("nu_1", 2, 0.2))
        rho = pm.Uniform("rho", -0.95, 0.95)
        kappa = pm.Normal("kappa", 1, 0.25)
        if curves:
            if fixed is None:
                r_m = pm.Uniform("r_m", R_LO, R_HI)
                nu_m = pm.Deterministic("nu_m", 1.0 + pm.Gamma("nu_m_1", 2, 0.1)) if heavy else None
            else:
                r_m, nu_m = pt.constant(float(fixed["r_m"])), pt.constant(float(fixed["nu_m"]))
            lam = pm.InverseGamma("lam", nu_m / 2, nu_m / 2, shape=nc, initval=np.ones(nc)) if heavy else pt.ones(nc)
            zs, mults = [], []
            for k, kind in enumerate(KINDS):
                beta = pm.Normal(f"beta_{kind}", 0, 0.5, shape=2)
                m_sd0 = pm.LogNormal(f"m_sd_{kind}", *SD_PRIOR) if fixed is None else pt.constant(float(fixed[f"m_sd_{kind}"]))
                m_sd = m_sd0 * pt.sqrt(lam)
                bend = pm.LogNormal(f"bend_{kind}", np.log(0.03), 0.8)
                u = pm.Normal(f"u_{kind}", 0, pt.sqrt(bend**2 + _VAR), shape=len(_VAR), initval=np.zeros(len(_VAR)))
                pm.Deterministic(f"coef_{kind}", pt.dot(_ROTATE, u))
                size = 0.5 * pt.log((u * pt.dot(tune["gram"][k], u)).sum() + tune["floor"][k] ** 2) - tune["ref"][k]
                mid, wk, knee = pt.dot(cov, beta) + size, tune["w"][:, k], tune["knee"][:, k]
                raw = pm.Normal(f"m_raw_{kind}", wk * mid, m_sd**wk, shape=nc)
                v = mid + m_sd ** (1 - wk) * (raw - wk * mid)
                soft = pt.softplus(v - knee)
                phi = knee + pt.log(soft)
                slope = -pt.softplus(knee - v) - pt.log(soft)
                pm.Potential(f"m_prior_{kind}", (0.5 * ((v - mid) ** 2 - (phi - mid) ** 2) / m_sd**2 + slope).sum())
                ln_m = pm.Deterministic(f"ln_m_{kind}", phi - size)  # ~ Normal(cov @ beta, m_sd0 sqrt(lam)) so far (as v9b)
                zs.append((ln_m - pt.dot(cov, beta)) / m_sd)
                mults.append(pm.Deterministic(f"mult_{kind}", pm.math.exp(ln_m)))
            # the two independent Normals above become one bivariate Normal with correlation r_m (given lam): add its log density, minus theirs
            pm.Potential("m_corr", (-0.5 * pt.log(1 - r_m**2) - (zs[0] ** 2 - 2 * r_m * zs[0] * zs[1] + zs[1] ** 2) / (2 * (1 - r_m**2)) + (zs[0] ** 2 + zs[1] ** 2) / 2).sum())
        res, scale = [], []
        for k, kind in enumerate(KINDS):
            a_sd = pm.LogNormal(f"a_sd_{kind}", np.log(0.03), 0.7)
            a = pm.Normal(f"a_{kind}", 0, a_sd, shape=nc)
            tau = pm.LogNormal(f"tau_{kind}", np.log(0.015), 0.7)
            yr = pm.Normal(f"year_{kind}", 0, tau, shape=ny)
            s_m = pm.Normal(f"s_m_{kind}", np.log(0.08), 0.7)
            s_sd = pm.LogNormal(f"s_sd_{kind}", np.log(0.6), 0.5)
            ln_s = pm.Normal(f"ln_s_{kind}", s_m, s_sd, shape=nc)
            sigma = pm.Deterministic(f"sigma_{kind}", pm.math.exp(ln_s))
            mean = y[:, k] - a[idx] - yr[yidx]
            if curves:
                b0, blag = bases[k]
                coef = model[f"coef_{kind}"]
                lng = pm.Normal(f"long_{kind}", 0, 0.05, shape=2)
                fnow = mults[k][idx] * pt.dot(b0, coef) + (lng[0] + lng[1] * cov[idx, 1]) * dry[:, 0]
                flag = mults[k][idx] * pt.dot(blag, coef) + (lng[0] + lng[1] * cov[idx, 1]) * dry[:, 1]
                mean = mean - fnow + kappa * flag
            res.append(mean / sigma[idx])
            scale.append(sigma[idx])
        q = (res[0] ** 2 - 2 * rho * res[0] * res[1] + res[1] ** 2) / (1 - rho**2)
        logp = (
            pt.gammaln((nu + 2) / 2) - pt.gammaln(nu / 2) - pt.log(nu * np.pi) - 0.5 * pt.log(1 - rho**2)
            - pt.log(scale[0]) - pt.log(scale[1]) - (nu + 2) / 2 * pt.log1p(q / nu)
        )  # fmt: skip
        pm.Potential("y", logp.sum())
    return model


NAMES = ["nu", "rho", "kappa"] + [f"{n}_{k}" for k in KINDS for n in ("a", "year", "sigma", "coef", "beta", "mult", "long", "bend", "m_sd", "tau")]
KEY = ["nu", "rho", "kappa", "r_m", "nu_m"] + [f"{n}_{k}" for k in KINDS for n in ("coef", "bend", "beta", "m_sd", "long", "tau", "a_sd", "s_m", "s_sd")]


def tuning(post, data: dict, fixed: dict | None = None) -> dict:
    """v9b's coordinates (per outcome w, knee, gram, floor, ref); with ``fixed`` the spreads are filled in as constants first."""
    if fixed is not None:
        post = post.assign({f"m_sd_{k}": post["kappa"] * 0 + float(fixed[f"m_sd_{k}"]) for k in KINDS})
    return _h.tuning(post, data)


def _sig_log(x: float) -> tuple[float, float]:
    """ln sigmoid(x), ln (1 - sigmoid(x))."""
    return -float(np.logaddexp(0, -x)), -float(np.logaddexp(0, x))


class Redraw(BlockedStep):
    """The multiplier block of v11 (module docstring). Flags used only by check_redraw_corr.py: SCALES (scale step and lam), FREE (which of
    the four scale coordinates move), LAM (draw lam), SPREAD (spread moves), ONLY (redraw and spread-move only this outcome)."""

    name = "redraw"
    stats_dtypes_shapes = {"redrawn": (np.float64, []), "nu_m_moved": (np.float64, []), "spread_moved": (np.float64, [])}
    TAIL, FINE, CELLS = _h.Redraw.TAIL, _h.Redraw.FINE, _h.Redraw.CELLS
    SCALE_STEPS, JUMPS = 10, np.array([0.06, 0.06, 0.15, 0.3])  # ln m_sd_area, ln m_sd_yield, r_m (interval coordinate), ln(nu_m - 1)
    SPREAD_STEPS, SPREAD_JUMP = 5, 0.15
    TOP = 700.0
    SCALES, LAM, SPREAD = True, True, True
    FREE: tuple[int, ...] = (0, 1, 2, 3)
    ONLY: int | None = None
    log_grid = staticmethod(_h.Redraw.log_grid)
    to_ln_m = staticmethod(_h.Redraw.to_ln_m)
    to_raw = staticmethod(_h.Redraw.to_raw)
    _state_class = StepMethodState

    def __init__(self, vars, data: dict, y: np.ndarray, tune_: dict, fixed: dict | None = None, model=None, blocked: bool = True, rng=None):
        self.vars, self.y, self.t, self.fixed = vars, y, tune_, fixed
        self.idx, self.yidx, self.cov = data["idx"], data["yidx"], data["cov"]
        assert (np.diff(self.idx) >= 0).all()
        self.first = np.flatnonzero(np.r_[True, np.diff(self.idx) > 0])
        bases, self.dry = design(data["x"])
        self.bases = [(b @ _ROTATE, lag @ _ROTATE) for b, lag in bases]
        self.alpha = 1 - np.asarray(tune_["w"])  # (country, outcome): how far each effect moves with its spread in ``spread_move``
        self.rng = np.random.default_rng(rng)

    # ---- coordinates
    def theta(self, q: dict) -> np.ndarray:
        """The four scale coordinates: ln m_sd_area, ln m_sd_yield, r_m's interval coordinate, ln(nu_m - 1)."""
        if self.fixed is not None:
            f = self.fixed
            r = (float(f["r_m"]) - R_LO) / (R_HI - R_LO)
            return np.array([np.log(f["m_sd_area"]), np.log(f["m_sd_yield"]), np.log(r / (1 - r)), np.log(f["nu_m"] - 1)], dtype=float)
        return np.array([float(q["m_sd_area_log__"]), float(q["m_sd_yield_log__"]), float(q["r_m_interval__"]), float(q["nu_m_1_log__"])])

    @staticmethod
    def natural_scales(th: np.ndarray) -> tuple[np.ndarray, float, float]:
        return np.exp(th[:2]), R_LO + (R_HI - R_LO) / (1 + np.exp(-th[2])), 1 + float(np.exp(th[3]))

    def _put(self, q: dict, th: np.ndarray) -> None:
        if self.fixed is not None:
            return
        for j, n in enumerate(("m_sd_area_log__", "m_sd_yield_log__", "r_m_interval__", "nu_m_1_log__")):
            q[n] = np.asarray(th[j], dtype=np.asarray(q[n]).dtype)

    def _natural(self, q: dict, k: int) -> dict:
        """As v9b: per outcome the mean without the multiplier part and the curve part per unit of multiplier (units of sigma), coordinates."""
        o, u = KINDS[k], q[f"u_{KINDS[k]}"]
        size = 0.5 * np.log(u @ self.t["gram"][k] @ u + self.t["floor"][k] ** 2) - self.t["ref"][k]
        prior = self.cov @ q[f"beta_{o}"]
        lng = q[f"long_{o}"][0] + q[f"long_{o}"][1] * self.cov[self.idx, 1]
        sigma = np.exp(q[f"ln_s_{o}"])[self.idx]
        rest = self.y[:, k] - q[f"a_{o}"][self.idx] - q[f"year_{o}"][self.yidx] - lng * (self.dry[:, 0] - q["kappa"] * self.dry[:, 1])
        unit = (self.bases[k][0] - q["kappa"] * self.bases[k][1]) @ u
        s = self.natural_scales(self.theta(q))[0][k]
        return {
            "rest": rest / sigma, "unit": unit / sigma, "prior": prior, "mid": prior + size, "size": size,
            "m_sd": s * np.exp(0.5 * q["lam_log__"]), "w": self.t["w"][:, k], "knee": self.t["knee"][:, k],
        }  # fmt: skip

    # ---- densities
    def data_ll(self, ln_m: np.ndarray, p: dict, other: np.ndarray, nu: float, rho: float) -> np.ndarray:
        """ln likelihood of each country's rows (both outcomes, bivariate t) as a function of this outcome's ln m; country x candidate."""
        r = p["rest"][:, None] - p["unit"][:, None] * np.exp(np.minimum(ln_m, 50.0))[self.idx]
        z = (r**2 - 2 * rho * r * other[:, None] + other[:, None] ** 2) / (1 - rho**2)
        ll = np.add.reduceat(np.log1p(z / nu), self.first, axis=0) * (-(nu + 2) / 2)
        a = ln_m + p["size"] - p["knee"][:, None]
        return np.where(np.abs(a) > self.TOP, -np.inf, ll)

    def density(self, ln_m: np.ndarray, pc: dict, other: np.ndarray, nu: float, rho: float) -> np.ndarray:
        """Conditional density of ln m given the other outcome's (``pc`` carries the conditional prior mean and SD as prior, m_sd)."""
        return self.data_ll(ln_m, pc, other, nu, rho) - 0.5 * ((ln_m - pc["prior"][:, None]) / pc["m_sd"][:, None]) ** 2

    def log_q(self, x: np.ndarray, p: dict, grids: list) -> np.ndarray:
        u = (x - p["prior"]) / p["m_sd"]
        cauchy = np.log(self.TAIL) - np.log(np.pi * p["m_sd"]) - np.log1p(u**2)
        parts = [np.log((1 - self.TAIL) / 2) + self.log_grid(x, p, *g) for g in grids]
        return np.logaddexp(np.logaddexp(parts[0], parts[1]), cauchy)

    def other(self, parts: list, ln_m: list, k: int) -> np.ndarray:
        o = 1 - k
        return parts[o]["rest"] - parts[o]["unit"] * np.exp(np.minimum(ln_m[o], 50.0))[self.idx]

    def conditional(self, parts: list, ln_m: list, k: int, th: np.ndarray, lam: np.ndarray) -> dict:
        """parts[k] with the prior of ln m_k given ln m_other and lam: Normal(prior + r s_k / s_o e_o, s_k sqrt(lam (1 - r^2)))."""
        s, r, _ = self.natural_scales(th)
        e_o = ln_m[1 - k] - parts[1 - k]["prior"]
        return parts[k] | {"prior": parts[k]["prior"] + r * s[k] / s[1 - k] * e_o, "m_sd": s[k] * np.sqrt(lam * (1 - r**2))}

    @staticmethod
    def collapsed(th: np.ndarray, e: np.ndarray) -> float:
        """ln posterior of the four scale coordinates given the effects e (country x outcome), lam integrated out (bivariate t), priors
        and the coordinates' Jacobians included."""
        s, r, v = Redraw.natural_scales(th)
        za, zy = e[:, 0] / s[0], e[:, 1] / s[1]
        q = (za**2 - 2 * r * za * zy + zy**2) / (1 - r**2)
        n = len(e)
        ll = n * (gammaln((v + 2) / 2) - gammaln(v / 2) - np.log(v) - th[0] - th[1] - 0.5 * np.log(1 - r**2)) - (v + 2) / 2 * np.log1p(q / v).sum()
        lp = -0.5 * (((th[:2] - SD_PRIOR[0]) / SD_PRIOR[1]) ** 2).sum() + 2 * th[3] - 0.1 * np.exp(th[3]) + sum(_sig_log(th[2]))
        return float(ll + lp)

    @staticmethod
    def mahalanobis(th: np.ndarray, e: np.ndarray) -> np.ndarray:
        s, r, _ = Redraw.natural_scales(th)
        za, zy = e[:, 0] / s[0], e[:, 1] / s[1]
        return (za**2 - 2 * r * za * zy + zy**2) / (1 - r**2)

    # ---- moves
    def redraw(self, parts: list, ln_m: list, k: int, th: np.ndarray, lam: np.ndarray, nu: float, rho: float) -> float:
        """v9b's mixture proposal for outcome k's multipliers from their conditional; updates ln_m[k]; returns the share moved."""
        p = self.conditional(parts, ln_m, k, th, lam)
        other = self.other(parts, ln_m, k)
        n = len(self.first)
        mids = (self.CELLS[:-1] + self.CELLS[1:]) / 2
        width = self.CELLS[1] - self.CELLS[0]
        lp = self.density(p["prior"][:, None] + p["m_sd"][:, None] * mids, p, other, nu, rho)
        fine_lo = mids[np.argmax(lp, axis=1)] - 1.5 * width
        fine_step = 3 * width / self.FINE
        lpf = self.density(p["prior"][:, None] + p["m_sd"][:, None] * (fine_lo[:, None] + fine_step * (np.arange(self.FINE) + 0.5)), p, other, nu, rho)
        grids = [(np.full(n, self.CELLS[0]), width, lp), (fine_lo, fine_step, lpf)]
        now = ln_m[k]
        new = np.empty(n)
        kind = self.rng.choice(3, size=n, p=[(1 - self.TAIL) / 2, (1 - self.TAIL) / 2, self.TAIL])
        for j, (lo, step, g) in enumerate(grids):
            cum = np.cumsum(np.exp(g - g.max(1, keepdims=True)), axis=1)
            pick = np.minimum((cum < self.rng.uniform(size=n)[:, None] * cum[:, -1:]).sum(1), g.shape[1] - 1)
            draw = p["prior"] + p["m_sd"] * (lo + step * (pick + self.rng.uniform(size=n)))
            new = np.where(kind == j, draw, new)
        new = np.where(kind == 2, p["prior"] + p["m_sd"] * self.rng.standard_cauchy(n), new)
        d = self.density(np.column_stack([now, new]), p, other, nu, rho)
        ratio = d[:, 1] - d[:, 0] + self.log_q(now, p, grids) - self.log_q(new, p, grids)
        go = np.log(self.rng.uniform(size=n)) < ratio
        ln_m[k] = np.where(go, new, now)
        return float(go.mean())

    def scale_step(self, th: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, list[float]]:
        f_now, moved = self.collapsed(th, e), []
        free = np.zeros(4)
        free[list(self.FREE)] = 1
        for _ in range(self.SCALE_STEPS):
            new = th + free * self.JUMPS * self.rng.normal(size=4)
            f_new = self.collapsed(new, e)
            go = bool(np.log(self.rng.uniform()) < f_new - f_now)
            th, f_now = (new, f_new) if go else (th, f_now)
            moved.append(float(go))
        return th, moved

    def spread_move(self, parts: list, ln_m: list, k: int, th: np.ndarray, lam: np.ndarray, nu: float, rho: float) -> tuple[np.ndarray, list[float]]:
        """ln m_sd_k += d with every effect e_k[c] scaled by exp(alpha[c] d), alpha = 1 - w (module docstring); Metropolis with the
        Jacobian exp(d sum(alpha)). Target: prior of ln m_sd_k x bivariate Normal of the effects given lam x likelihood."""
        p, other, a = parts[k], self.other(parts, ln_m, k), self.alpha[:, k]
        e = ln_m[k] - p["prior"]
        e_o = ln_m[1 - k] - parts[1 - k]["prior"]

        def prior_part(e_k: np.ndarray, t: np.ndarray) -> float:
            pair = np.column_stack([e_k, e_o]) if k == 0 else np.column_stack([e_o, e_k])
            return float(-len(e_k) * t[k] - 0.5 * (self.mahalanobis(t, pair) / lam).sum() - 0.5 * ((t[k] - SD_PRIOR[0]) / SD_PRIOR[1]) ** 2)

        cur_ll = float(self.data_ll(ln_m[k][:, None], p, other, nu, rho).sum())
        cur_pr = prior_part(e, th)
        moved = []
        for _ in range(self.SPREAD_STEPS):
            d = self.SPREAD_JUMP * self.rng.normal()
            e_new = e * np.exp(a * d)
            t_new = th.copy()
            t_new[k] += d
            new_ll = float(self.data_ll((p["prior"] + e_new)[:, None], p, other, nu, rho).sum())
            new_pr = prior_part(e_new, t_new)
            ratio = new_ll - cur_ll + new_pr - cur_pr + d * a.sum()
            go = bool(np.isfinite(new_ll) and np.log(self.rng.uniform()) < ratio)
            if go:
                e, th, cur_ll, cur_pr = e_new, t_new, new_ll, new_pr
            moved.append(float(go))
        ln_m[k] = p["prior"] + e
        return th, moved

    def step(self, point):
        q = dict(point)
        nu, rho = 1 + np.exp(q["nu_1_log__"]), -0.95 + 1.9 / (1 + np.exp(-q["rho_interval__"]))
        th = self.theta(q)
        lam = np.exp(q["lam_log__"])
        parts = [self._natural(q, k) for k in (0, 1)]
        ln_m = [self.to_ln_m(q[f"m_raw_{o}"], p) for o, p in zip(KINDS, parts, strict=True)]
        ks = (0, 1) if self.ONLY is None else (self.ONLY,)
        taken = [self.redraw(parts, ln_m, k, th, lam, nu, rho) for k in ks]
        moved, spread = [], []
        if self.SCALES:
            e = np.column_stack([ln_m[k] - parts[k]["prior"] for k in (0, 1)])
            if self.fixed is None:
                th, moved = self.scale_step(th, e)
            if self.LAM:
                v = self.natural_scales(th)[2]
                lam = 1 / self.rng.gamma((v + 2) / 2, 2 / (v + self.mahalanobis(th, e)))
            if self.SPREAD and self.fixed is None:
                for k in ks:
                    th, acc = self.spread_move(parts, ln_m, k, th, lam, nu, rho)
                    spread += acc
            self._put(q, th)
            q["lam_log__"] = np.log(lam)
            parts = [self._natural(q, k) for k in (0, 1)]
        for k, o in enumerate(KINDS):
            q[f"m_raw_{o}"] = self.to_raw(ln_m[k], parts[k])  # the coordinates of ln m for the current scales and lam
        stats = {"redrawn": float(np.mean(taken)), "nu_m_moved": float(np.mean(moved)) if moved else 0.0, "spread_moved": float(np.mean(spread)) if spread else 0.0}
        return q, [stats]


def sample(data: dict, y: np.ndarray | None = None, keep: int = 1000, seed: int = 1, fixed: dict | None = None, **kw) -> dict:
    """As v9b's ``sample``. Without curves (no-drought fit) plain nutpie on what is left. Output carries v9b's per-outcome names, plus r_m."""
    import arviz as az

    opts = {**SAMPLE, **kw}
    ta = opts.pop("target_accept")
    curves = has_curves(data)
    y_ = data["y"] if y is None else y
    if curves:
        tune = tuning(pilot(build(data, y, heavy=False, fixed=fixed), seed)[0], data, fixed)
        model = build(data, y, tune, fixed=fixed)
        post, starts = pilot(model, seed + 500)
        names = ("lam", "nu_m_1", "r_m", "m_sd_area", "m_sd_yield") if fixed is None else ("lam",)
        gibbs = [model.rvs_to_values[model[n]] for n in names]
        hmc = [v for v in model.value_vars if v.name not in {g.name for g in gibbs}]
        cov = metric(curvature(model, _unconstrained(model, post, [(j % 4, 149 - 12 * (j // 4)) for j in range(12)]), hmc)[0])
        with model:
            step = pm.NUTS(vars=hmc, scaling=cov, is_cov=True, target_accept=ta)
            hop = Redraw([model.rvs_to_values[model[f"m_raw_{k}"]] for k in KINDS] + gibbs, data, y_, tune, fixed=fixed)
            idata = pm.sample(**opts, cores=4, step=[step, hop], initvals=starts[: opts["chains"]], random_seed=seed, progressbar=False)
    else:
        model = build(data, y)
        with model:
            idata = pm.sample(**opts, target_accept=ta, random_seed=seed, nuts_sampler="nutpie", nuts_sampler_kwargs=dict(LOW_RANK), progressbar=False)
    post = idata.posterior
    n = opts["chains"] * opts["draws"]
    pick = np.linspace(0, n - 1, min(keep, n)).astype(int)

    def get(v: str) -> np.ndarray:
        return post[v].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()[pick]

    m, nc, nk = len(pick), len(data["iso"]), len(KNOTS) - 1
    out = {v: get(v) for v in ("nu", "rho", "kappa", *(f"{x}_{k}" for k in KINDS for x in ("a", "year", "sigma", "tau")))}
    for k in KINDS:
        out[f"coef_{k}"] = get(f"coef_{k}") if curves else np.zeros((m, nk))
        out[f"long_{k}"] = get(f"long_{k}") if curves else np.zeros((m, 2))
        out[f"bend_{k}"] = get(f"bend_{k}") if curves else np.full(m, np.nan)
        out[f"mult_{k}"] = get(f"mult_{k}") if curves else np.ones((m, nc))
        out[f"beta_{k}"] = get(f"beta_{k}") if curves else np.zeros((m, 2))
        if curves and fixed is None:
            out[f"m_sd_{k}"] = get(f"m_sd_{k}")
        else:
            out[f"m_sd_{k}"] = np.full(m, float(fixed[f"m_sd_{k}"]) if fixed else np.nan)
    out["lam"] = get("lam") if curves else np.ones((m, nc))
    for name in ("r_m", "nu_m"):
        out[name] = get(name) if curves and fixed is None else np.full(m, float(fixed[name]) if fixed else np.nan)
    for k in KINDS:  # v9b names, so that fit.py, simulate.py and the tables read v11 unchanged
        out[f"nu_m_{k}"], out[f"lam_{k}"] = out["nu_m"], out["lam"]
    s = az.summary(idata, var_names=[v for v in KEY if v in post], round_to="none")
    out["rhat"], out["worst"] = np.array(float(s["r_hat"].max())), np.array(str(s["r_hat"].astype(float).idxmax()))
    out["ess"] = np.array(float(s["ess_bulk"].min()))
    full = az.summary(idata, round_to="none")
    r_all = full["r_hat"].astype(float)
    out["rhat_all"], out["worst_all"] = np.array(float(r_all.max())), np.array(str(r_all.idxmax()))
    out["n_above"], out["ess_all"] = np.array(int((r_all > 1.01).sum())), np.array(float(full["ess_bulk"].astype(float).min()))
    out["m_sd_rhat"] = np.array([float(s.loc[f"m_sd_{k}", "r_hat"]) if f"m_sd_{k}" in s.index else np.nan for k in KINDS])
    out["r_m_rhat"] = np.array(float(s.loc["r_m", "r_hat"]) if "r_m" in s.index else np.nan)
    out["centred"], out["knee"] = (tune["w"], tune["knee"]) if curves else (np.zeros((nc, 2)), np.zeros((nc, 2)))
    st = idata.sample_stats
    out["divergences"] = np.array(int(st["diverging"].sum()))
    for name in ("redrawn", "nu_m_moved", "spread_moved"):
        out[name] = np.array(float(st[name].mean())) if name in st else np.array(np.nan)
    out["steps"] = st["n_steps"].mean("draw").to_numpy().round() if "n_steps" in st else np.zeros(opts["chains"])
    out["div_chain"] = st["diverging"].sum("draw").to_numpy()
    return out
