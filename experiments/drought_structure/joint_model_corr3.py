"""
v11c (20 Dec, Jan: yes, one attempt, v10 as fallback): the model and priors of v11 (joint_model_corr.py) and the moves of v11b
(joint_model_corr2.py), plus one new move, CURVE. ``build`` is v11's own function; the two earlier files are not changed.

Why v11b crawled on the real data (humps_*.py, 20 Dec): the area curve has two shapes (a sudden drop below index -1.5, or a more even fall).
With the area multipliers held, the other shape lies 10-180 ln units down; with them summed out no valley is deeper than about 2.

CURVE changes theta = (u_area (the curve's rotated steps), ln bend_area, ln m_sd_area, r_m's coordinate, beta_area) together with the area
multipliers and, for the countries whose data fix their multiplier (WIDE), the area noise level ln s_area[c]. lam is summed out (the two
multipliers are then bivariate t) and redrawn from its exact conditional right after. Everything else is held, the yield multipliers too.
One proposal: theta' by a symmetric jump; then per country (ln s, ln m) from a proposal q(. | theta') built on grids from that country's own
conditional density given theta'; then accept all or nothing with
    sum_c [ln pi(m', s' | theta') - ln q(m', s' | theta')] - the same at the current state + ln prior(theta') - ln prior(theta) + ln Jacobian.
q is an exact density (piecewise linear between grid points, plus a small Cauchy / Normal tail), so the move leaves the posterior unchanged
however coarse the grid is; a fine grid only makes the bracket nearly free of noise, i.e. the multipliers are in effect summed out.
Jumps: (1) random walk in all of theta with the pilot's covariance, updated during warm-up only and then frozen; (2) ln bend += d with every
step of the curve scaled by its prior SD, sqrt(bend'^2 + var_j) / sqrt(bend^2 + var_j), Jacobian the product of the scalings.
With ``fixed`` (placebo) m_sd_area and r_m stay where they are.
Exact check: check_redraw_corr3.py.
"""

import importlib.util
import time

from pathlib import Path

import numba as nb
import numpy as np

_spec = importlib.util.spec_from_file_location("joint_model_corr2", Path(__file__).resolve().parent / "joint_model_corr2.py")
_b = importlib.util.module_from_spec(_spec)  # a private copy, as in v11b
_spec.loader.exec_module(_b)  # type: ignore[union-attr]
_c = _b._c

PANEL, YEARS, KNOTS, SAMPLE, LOW_RANK, KINDS = _c.PANEL, _c.YEARS, _c.KNOTS, _c.SAMPLE, _c.LOW_RANK, _c.KINDS
_VAR, _ROTATE = _c._VAR, _c._ROTATE
basis, load, design, level_weights, response, convergence = _c.basis, _c.load, _c.design, _c.level_weights, _c.response, _c.convergence
effects, loglik, start_tune, pilot, build = _c.effects, _c.loglik, _c.start_tune, _c.pilot, _c.build
R_LO, R_HI, SD_PRIOR, FIXED, NAMES, KEY, has_curves = _c.R_LO, _c.R_HI, _c.SD_PRIOR, _c.FIXED, _c.NAMES, _c.KEY, _c.has_curves
_tuning = _b.tuning
NU = len(_VAR)
WIDE = 40
DIM = NU + 5  # u_area, ln bend_area, ln m_sd_area, r_m's coordinate, beta_area (2)


@nb.njit(cache=False, fastmath=False)
def _row_sums(rest, unit, other, em, inv_s, first, last, nu, rho, out):  # noqa: ANN001, ANN202
    """out[j, i] = sum over the rows of country block j of ln(1 + z / nu), at the multipliers em[j, i] and noise 1 / inv_s[j]. ``rest`` and
    ``unit`` are in ln (not divided by the noise level), ``other`` is the yield residual in its own noise units. Logs are taken of products."""
    k1 = 1.0 / ((1.0 - rho * rho) * nu)
    n = em.shape[1]
    prod = np.empty(n)
    for j in range(len(first)):
        acc = out[j]
        for i in range(n):
            prod[i] = 1.0
            acc[i] = 0.0
        count = 0
        for t in range(first[j], last[j]):
            a, b, o = rest[t] * inv_s[j], unit[t] * inv_s[j], other[t]
            c0, c1 = o * o, 2.0 * rho * o
            for i in range(n):
                ra = a - b * em[j, i]
                prod[i] *= 1.0 + (ra * (ra - c1) + c0) * k1
            count += 1
            if count == 3:  # em <= e^50: three factors stay below 1e150
                count = 0
                for i in range(n):
                    if prod[i] > 1e100:
                        acc[i] += np.log(prod[i])
                        prod[i] = 1.0
        for i in range(n):
            acc[i] += np.log(prod[i])


def _linear_draw(x: np.ndarray, lp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw per row from the density that is linear between the points x (rows, sorted) with heights exp(lp)."""
    w = np.exp(lp - lp.max(1, keepdims=True))
    h = np.diff(x, axis=1)
    cum = np.cumsum(h * (w[:, 1:] + w[:, :-1]) / 2, axis=1)
    u = rng.uniform(size=len(x))[:, None] * cum[:, -1:]
    j = np.minimum((cum < u).sum(1), h.shape[1] - 1)
    r = np.arange(len(x))
    a, b, v = w[r, j], w[r, j + 1], rng.uniform(size=len(x))
    root = np.sqrt(a**2 + v * (b**2 - a**2))
    share = np.where(a + b > 0, v * (a + b) / np.maximum(a + root, 1e-300), v)  # inverse of the linear density's CDF within the cell
    return x[r, j] + h[r, j] * np.clip(share, 0, 1)


def _linear_logpdf(at: np.ndarray, x: np.ndarray, lp: np.ndarray) -> np.ndarray:
    """ln density of ``_linear_draw`` at one point per row (-inf outside the grid)."""
    top = lp.max(1, keepdims=True)
    w = np.exp(lp - top)
    h = np.diff(x, axis=1)
    total = (h * (w[:, 1:] + w[:, :-1]) / 2).sum(1)
    r = np.arange(len(x))
    j = np.clip((x <= at[:, None]).sum(1) - 1, 0, h.shape[1] - 1)
    share = np.where(h[r, j] > 0, (at - x[r, j]) / np.maximum(h[r, j], 1e-300), 0.0)
    val = w[r, j] + share * (w[r, j + 1] - w[r, j])
    with np.errstate(divide="ignore"):
        return np.where((at >= x[:, 0]) & (at <= x[:, -1]), np.log(np.maximum(val, 0)) - np.log(total), -np.inf)


def _quantile_nodes(x: np.ndarray, lp: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Points at the given quantiles of the linear density on (x, lp), half of its mass spread evenly over the range with any weight."""
    w = np.exp(lp - lp.max(1, keepdims=True))
    h = np.diff(x, axis=1)
    mass = h * (w[:, 1:] + w[:, :-1]) / 2
    mass = mass / mass.sum(1, keepdims=True)
    near = (np.maximum(w[:, 1:], w[:, :-1]) > 1e-4) * h  # also cover the flanks of a peak
    mass = 0.5 * mass + 0.5 * near / near.sum(1, keepdims=True)
    cum = np.concatenate([np.zeros((len(x), 1)), np.cumsum(mass, axis=1)], axis=1)
    out = np.empty((len(x), len(q)))
    for r in range(len(x)):
        out[r] = np.interp(q, cum[r], x[r])
    return out


def tuning(post, data: dict, fixed: dict | None = None) -> dict:
    """v11b's coordinates, plus the covariance of theta (``curve_cov``), and centre and spread of the area noise levels (``ln_s``), all from
    the pilot run. WIDE countries: the 40 whose data say most about their
    area multiplier (largest w) in that run; a rule on the pilot run, not a list of names, and it changes the sampler only."""
    out = _tuning(post, data, fixed)
    flat = {n: post[n].to_numpy().reshape(-1, *post[n].shape[2:]) for n in ("u_area", "bend_area", "beta_area", "sigma_area")}
    n = len(flat["bend_area"])
    cols = [flat["u_area"], np.log(flat["bend_area"])[:, None]]
    if fixed is None:
        r = (post["r_m"].to_numpy().reshape(-1) - R_LO) / (R_HI - R_LO)
        cols += [np.log(post["m_sd_area"].to_numpy().reshape(-1))[:, None], np.log(r / (1 - r))[:, None]]
    else:
        cols += [np.zeros((n, 2))]
    th = np.column_stack([*cols, flat["beta_area"]])
    ln_s = np.log(flat["sigma_area"])
    return out | {"curve_cov": np.cov(th.T), "ln_s": np.column_stack([ln_s.mean(0), ln_s.std(0)]), "wide": np.argsort(np.argsort(-out["w"][:, 0], kind="stable")) < WIDE}


class Redraw(_b.Redraw):
    """v11c's block (module docstring). Extra flags for check_redraw_corr3.py: CURVE (do the new move), OLD (do v11b's moves)."""

    stats_dtypes_shapes = {n: (np.float64, []) for n in ("redrawn", "nu_m_moved", "spread_moved", "pair_moved", "r_moved", "curve_moved", "bend_moved", "curve_scale", "old_seconds", "curve_seconds")}
    CURVE, OLD = True, True
    WALKS, BENDS = 30, 6  # jumps of kind (1) and (2) per iteration
    SIZES = (0.4, 1.0, 2.0)  # multiples of the tuned jump size, drawn independently of the state
    COARSE = np.sinh(np.linspace(-np.arcsinh(24.0), np.arcsinh(24.0), 61)) / 3  # +-8 conditional prior scales, closest near 0
    QS = np.linspace(0.004, 0.996, 60)
    S_NODES = np.sinh(np.linspace(-np.arcsinh(5.0), np.arcsinh(5.0), 15)) * 2  # +-10 pilot spreads of ln s, closest near the pilot mean
    S_FAR = np.array([-4.5, -3.0, -2.0, 2.0, 3.0, 4.5])  # and these ln units from it, in case the pilot put a country far off
    S_QS = np.linspace(0.01, 0.99, 12)
    TINY = 3e-4  # weight of the tails; a tail draw in one country usually wastes the whole proposal

    def __init__(self, vars, data: dict, y: np.ndarray, tune_: dict, **kw):
        super().__init__(vars, data, y, tune_, **kw)
        nc = len(self.first)
        self.last = np.r_[self.first[1:], len(self.idx)]
        cov = np.asarray(tune_.get("curve_cov", np.diag(np.full(DIM, 0.01))))
        self.base_cov = cov + np.diag(np.r_[np.full(NU, 1e-10), np.full(5, 1e-6)])
        self.s_mid, self.s_width = np.asarray(tune_.get("ln_s", np.column_stack([np.full(nc, np.log(0.06)), np.full(nc, 0.15)]))).T
        self.s_width = np.maximum(self.s_width, 0.1)
        self.wide = np.flatnonzero(np.asarray(tune_.get("wide", np.zeros(nc, bool))))
        self.dims = np.array([j for j in range(DIM) if self.fixed is None or j not in (NU + 1, NU + 2)])
        self.reset()

    def reset(self) -> None:
        self.tune, self.ln_jump, self.history, self.seen = True, np.log(2.38 / np.sqrt(len(self.dims))), [], 0
        self.set_chol(self.base_cov)

    def set_chol(self, cov: np.ndarray) -> None:
        sub = cov[np.ix_(self.dims, self.dims)]
        d = np.sqrt(np.diag(sub))
        self.chol = d[:, None] * np.linalg.cholesky(sub / d[:, None] / d[None] + 1e-6 * np.eye(len(d)))

    def setup_chain(self, rng, tune: int, draws: int) -> None:
        super().setup_chain(rng, tune, draws)
        self.reset()

    # ---- the collapsed block
    def curve_theta(self, q: dict) -> np.ndarray:
        th = self.theta(q)
        return np.r_[q["u_area"], float(q["bend_area_log__"]), th[0], th[2], q["beta_area"]].astype(float)

    @staticmethod
    def curve_prior(v: np.ndarray, free: bool) -> float:
        """ln prior of theta in its own coordinates: u given bend, ln bend, ln m_sd_area, r_m's coordinate, beta_area."""
        var = np.exp(2 * v[NU]) + _VAR
        lp = -0.5 * (v[:NU] ** 2 / var + np.log(var)).sum() - 0.5 * ((v[NU] - np.log(0.03)) / 0.8) ** 2 - 0.5 * (v[NU + 3 :] ** 2).sum() / 0.25
        if free:
            lp += -0.5 * ((v[NU + 1] - SD_PRIOR[0]) / SD_PRIOR[1]) ** 2 + sum(_c._sig_log(v[NU + 2]))
        return float(lp)

    def context(self, q: dict, ln_m_yield: np.ndarray, nu: float, rho: float) -> dict:
        """What the block holds fixed: residual of area without the multiplier part (ln), yield residual (noise units), yield effect."""
        lng = q["long_area"][0] + q["long_area"][1] * self.cov[self.idx, 1]
        rest = self.y[:, 0] - q["a_area"][self.idx] - q["year_area"][self.yidx] - lng * (self.dry[:, 0] - q["kappa"] * self.dry[:, 1])
        py = self._natural(q, 1)
        other = py["rest"] - py["unit"] * np.exp(np.minimum(ln_m_yield, 50.0))[self.idx]
        th = self.theta(q)
        return {
            "rest": np.ascontiguousarray(rest, float), "other": np.ascontiguousarray(other, float), "e_y": ln_m_yield - py["prior"], "sy": float(np.exp(th[1])),
            "v": 1 + float(np.exp(th[3])), "nu": float(nu), "rho": float(rho), "basis": self.bases[0][0] - q["kappa"] * self.bases[0][1],
            "s_m": float(q["s_m_area"]), "s_sd": float(np.exp(q["s_sd_area_log__"])),
        }  # fmt: skip

    def given(self, v: np.ndarray, ctx: dict) -> dict:
        """theta's side: curve part per unit of multiplier (ln), and location and scale of the t(v + 1) prior of ln m_area given yield's."""
        u = v[:NU]
        sa, r = np.exp(v[NU + 1]), R_LO + (R_HI - R_LO) / (1 + np.exp(-v[NU + 2]))
        zy = ctx["e_y"] / ctx["sy"]
        size = 0.5 * np.log(u @ self.t["gram"][0] @ u + self.t["floor"][0] ** 2) - self.t["ref"][0]
        return {
            "unit": ctx["basis"] @ u, "loc": self.cov @ v[NU + 3 :] + r * sa * zy, "scale": sa * np.sqrt((1 - r**2) * (ctx["v"] + zy**2) / (ctx["v"] + 1)),
            "shift": size - self.t["knee"][:, 0],
        }  # fmt: skip

    def ll(self, g: dict, ctx: dict, who: np.ndarray, ln_m: np.ndarray, ln_s: np.ndarray) -> np.ndarray:
        """ln density of (ln m, ln s) given theta for the countries ``who`` (rows) at the points ln_m: likelihood, t prior of ln m, prior of ln s."""
        out = np.empty(ln_m.shape)
        _row_sums(ctx["rest"], g["unit"], ctx["other"], np.exp(np.minimum(ln_m, 50.0)), np.exp(-ln_s), self.first[who], self.last[who], ctx["nu"], ctx["rho"], out)
        out *= -(ctx["nu"] + 2) / 2
        z = (ln_m - g["loc"][who, None]) / g["scale"][who, None]
        out -= (ctx["v"] + 2) / 2 * np.log1p(z**2 / (ctx["v"] + 1)) + np.log(g["scale"][who, None])
        out -= ((self.last - self.first)[who] * ln_s + 0.5 * ((ln_s - ctx["s_m"]) / ctx["s_sd"]) ** 2)[:, None]
        return np.where(np.abs(ln_m + g["shift"][who, None]) > self.TOP, -np.inf, out)

    @staticmethod
    def log_area(x: np.ndarray, lp: np.ndarray) -> np.ndarray:
        """ln of the area under the density that is linear between the points x (last axis)."""
        top = lp.max(-1, keepdims=True)
        w = np.exp(lp - top)
        return np.log((np.diff(x, axis=-1) * (w[..., 1:] + w[..., :-1]) / 2).sum(-1)) + top[..., 0]

    def propose(self, g: dict, ctx: dict, ln_s: np.ndarray, now: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per country (ln m, ln s) drawn from q(. | theta) (``now`` = None) or the given one; and per country ln pi - ln q there."""
        nc, every, wide = len(self.first), np.arange(len(self.first)), self.wide
        s = ln_s.copy()
        ln_qs = np.zeros(nc)
        if len(wide):  # ln s first, from its marginal (multipliers summed out) on a coarse grid round the pilot mean, refined where its mass is
            xs = np.concatenate([self.s_width[wide, None] * self.S_NODES, np.tile(self.S_FAR, (len(wide), 1))], axis=1)
            xs = np.sort(self.s_mid[wide, None] + xs, axis=1)
            k = xs.shape[1]
            x = g["loc"][wide, None] + g["scale"][wide, None] * self.COARSE
            lp = self.ll(g, ctx, np.repeat(wide, k), np.repeat(x, k, axis=0), xs.ravel()).reshape(len(wide), k, -1)
            xs = np.sort(np.concatenate([xs, _quantile_nodes(xs, self.log_area(x[:, None], lp), self.S_QS)], axis=1), axis=1)
            x = np.sort(np.concatenate([x, _quantile_nodes(x, np.logaddexp.reduce(lp, axis=1), self.QS)], axis=1), axis=1)
            k = xs.shape[1]
            lp = self.ll(g, ctx, np.repeat(wide, k), np.repeat(x, k, axis=0), xs.ravel()).reshape(len(wide), k, -1)
            marg = self.log_area(x[:, None], lp)
            if now is None:
                draw = _linear_draw(xs, marg, self.rng)
                tail = self.rng.uniform(size=len(wide)) < self.TINY
                s[wide] = np.where(tail, self.s_mid[wide] + 4 * self.s_width[wide] * self.rng.normal(size=len(wide)), draw)
            else:
                s[wide] = now[1][wide]
            zt = (s[wide] - self.s_mid[wide]) / (4 * self.s_width[wide])
            ln_tail = np.log(self.TINY) - 0.5 * zt**2 - 0.5 * np.log(2 * np.pi) - np.log(4 * self.s_width[wide])
            ln_qs[wide] = np.logaddexp(np.log1p(-self.TINY) + _linear_logpdf(s[wide], xs, marg), ln_tail)
        x = g["loc"][:, None] + g["scale"][:, None] * self.COARSE
        more = _quantile_nodes(x, self.ll(g, ctx, every, x, s), self.QS)
        x = np.sort(np.concatenate([x, more], axis=1), axis=1)
        lp = self.ll(g, ctx, every, x, s)
        if now is None:
            m = np.where(self.rng.uniform(size=nc) < self.TINY, g["loc"] + g["scale"] * self.rng.standard_cauchy(nc), _linear_draw(x, lp, self.rng))
        else:
            m = now[0]
        zt = (m - g["loc"]) / g["scale"]
        ln_tail = np.log(self.TINY) - np.log(np.pi * g["scale"]) - np.log1p(zt**2)
        ln_q = np.logaddexp(np.log1p(-self.TINY) + _linear_logpdf(m, x, lp), ln_tail) + ln_qs
        return m, s, self.ll(g, ctx, every, m[:, None], s)[:, 0] - ln_q

    def curve_move(self, q: dict, ln_m: list, nu: float, rho: float) -> tuple[float, float]:
        """The new move; updates q (u_area, bend, spread, r_m, beta, ln_s, lam) and ln_m[0]; returns the two acceptance rates."""
        ctx, free = self.context(q, ln_m[1], nu, rho), self.fixed is None
        v, s, m = self.curve_theta(q), np.array(q["ln_s_area"], dtype=float), ln_m[0]
        z = self.propose(self.given(v, ctx), ctx, s, (m, s))[2].sum() + self.curve_prior(v, free)
        kinds = np.array([0] * self.WALKS + [1] * self.BENDS)
        taken: tuple[list, list] = ([], [])
        for kind in self.rng.permutation(kinds):
            new, jac = v.copy(), 0.0
            if kind == 0:
                size = self.rng.choice(self.SIZES)
                new[self.dims] += size * np.exp(self.ln_jump) * (self.chol @ self.rng.normal(size=len(self.dims)))
            else:
                new[NU] += self.rng.choice((0.15, 0.5, 1.2)) * self.rng.normal()
                ratio = np.sqrt((np.exp(2 * new[NU]) + _VAR) / (np.exp(2 * v[NU]) + _VAR))
                new[:NU] *= ratio
                jac = float(np.log(ratio).sum())
            go = False
            if abs(new[NU + 2]) < 30 and new[NU + 1] < 5 and abs(new[NU]) < 15:
                m2, s2, z2 = self.propose(self.given(new, ctx), ctx, s)
                z2 = z2.sum() + self.curve_prior(new, free)
                go = bool(np.isfinite(z2) and np.log(self.rng.uniform()) < z2 - z + jac)
                if go:
                    v, s, m, z = new, s2, m2, z2
            taken[kind].append(float(go))
            if self.tune and kind == 0:  # warm-up only: jump size towards 25% acceptance
                self.seen += 1
                self.ln_jump = max(self.ln_jump + (float(go) - 0.25) * min(0.5, 5 / np.sqrt(self.seen)), np.log(0.02))
        if self.tune:
            self.history.append(v)
            if len(self.history) % 100 == 0:
                part = np.array(self.history[len(self.history) // 3 :])
                weight = len(part) / (len(part) + 100)
                self.set_chol(weight * np.cov(part.T) + (1 - weight) * self.base_cov)
        for n, val in (("u_area", v[:NU]), ("bend_area_log__", v[NU]), ("beta_area", v[NU + 3 :]), ("ln_s_area", s)):
            q[n] = np.asarray(val, dtype=np.asarray(q[n]).dtype)
        if free:
            for n, val in (("m_sd_area_log__", v[NU + 1]), ("r_m_interval__", v[NU + 2])):
                q[n] = np.asarray(val, dtype=np.asarray(q[n]).dtype)
        ln_m[0] = m
        th = self.theta(q)
        e = np.column_stack([m - self.cov @ v[NU + 3 :], ctx["e_y"]])
        q["lam_log__"] = np.log(1 / self.rng.gamma((ctx["v"] + 2) / 2, 2 / (ctx["v"] + self.mahalanobis(th, e))))
        return float(np.mean(taken[0])) if taken[0] else 0.0, float(np.mean(taken[1])) if taken[1] else 0.0

    def step(self, point):
        q, stats, clock = dict(point), dict.fromkeys(_b.Redraw.stats_dtypes_shapes, 0.0), [time.perf_counter()]
        if self.OLD:
            names, self.stats_dtypes_shapes = self.stats_dtypes_shapes, _b.Redraw.stats_dtypes_shapes  # v11b's step labels its own five statistics
            try:
                q, st = super().step(q)
            finally:
                self.stats_dtypes_shapes = names
            stats = st[0]
        moved = (0.0, 0.0)
        clock.append(time.perf_counter())
        if self.CURVE:
            nu, rho = 1 + np.exp(q["nu_1_log__"]), -0.95 + 1.9 / (1 + np.exp(-q["rho_interval__"]))
            ln_m = [self.to_ln_m(q[f"m_raw_{o}"], self._natural(q, k)) for k, o in enumerate(KINDS)]
            moved = self.curve_move(q, ln_m, nu, rho)
            for k, o in enumerate(KINDS):
                q[f"m_raw_{o}"] = self.to_raw(ln_m[k], self._natural(q, k))
        return q, [stats | {"curve_moved": moved[0], "bend_moved": moved[1], "curve_scale": float(np.exp(self.ln_jump)), "old_seconds": clock[1] - clock[0], "curve_seconds": time.perf_counter() - clock[1]}]


_c.Redraw, _c.tuning = Redraw, tuning  # v11's ``sample`` then runs with this block and these coordinates


def progress(every: int = 100):  # noqa: ANN201
    """Callback for pm.sample: one line per chain and ``every`` iterations, with means over those iterations (reads only, changes no draw)."""
    seen: dict = {}

    def note(trace, draw) -> None:  # noqa: ANN001, ARG001
        now = time.perf_counter()
        c = seen.setdefault(draw.chain, {"n": 0, "at": now, "rows": []})
        st: dict = {}
        for part in draw.stats:
            st |= part
        c["n"] += 1
        c["rows"].append([float(np.asarray(st.get(k, np.nan)).item()) for k in ("tree_size", "step_size", "old_seconds", "curve_seconds", "curve_moved")])
        if len(c["rows"]) == every:
            a = np.mean(c["rows"], axis=0)
            print(
                f"progress {time.strftime('%T')} chain {draw.chain} iteration {c['n']} ({'warm-up' if draw.tuning else 'draws'}): {(now - c['at']) / every:.2f} s per iteration, "
                f"v11b's moves {a[2]:.2f} s, new move {a[3]:.2f} s, {a[0]:.0f} NUTS steps of size {a[1]:.4f}, walk accepted {a[4]:.2f}", flush=True,
            )  # fmt: skip
            c["at"], c["rows"] = now, []

    return note


def sample(data: dict, y: np.ndarray | None = None, **kw) -> dict:
    """v11's ``sample`` with this file's block, plus the progress lines."""
    return _c.sample(data, y, **({"callback": progress()} if has_curves(data) else {}), **kw)
