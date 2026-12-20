"""
v11b (19 Dec, coordinator: option 1 after v11 failed the v10-truth sets): the model and priors of v11 (joint_model_corr.py), only the
sampler of the multiplier block changes. ``build`` is v11's own function. joint_model_corr.py itself is not changed.

Why v11 crawled (r_m ESS 9-45 in all 20 sets with the v10 truth; 12-25 in the two sets without a drought signal):
(1) r_m moved only given the multipliers: 173 pairs fix a correlation closely, so each step was small; (2) near r_m = 1 a country's two
multipliers are tied, and redrawing one given the other, or scaling one outcome's effects with its spread, can move neither far.

Notation: e_k[c] = ln m_k[c] - cov @ beta_k; z_k = e_k / (m_sd_k sqrt(lam)); given lam, (z_area, z_yield) ~ Normal(0, [[1, r], [r, 1]]).
Added, after v11's redraws (area given yield, yield given area):
  PAIR  each country's two multipliers together, along the two diagonals p = (z_area + z_yield) / sqrt 2 and q = (z_area - z_yield) /
        sqrt 2, which are independent a priori with variances 1 + r and 1 - r. p is redrawn given q and q given p with v9b's grid / fine
        grid / Cauchy proposal and a Metropolis correction. Jacobian: (e_area, e_yield) -> (p, q) is linear with a constant
        determinant at fixed spreads and lam, so it cancels.
  R     r_m with the multipliers of outcome k, outcome o held: r -> r', and for every country in a random set A,
            z_k' = r' z_o + c (z_k - r z_o),  c = sqrt((1 - r'^2) / (1 - r^2)),
        i.e. the part of z_k not explained by z_o keeps its size in prior SD. Countries outside A keep both multipliers.
        Jacobian: c^|A| (d z_k' / d z_k = c per moved country). Target: likelihood x bivariate Normal given lam x Uniform prior of r_m; the
        proposal is symmetric in r_m's interval coordinate, so that coordinate's Jacobian (R_HI - R_LO) s (1 - s) also enters.
  SPREAD  ln m_sd_k += d and e_k' = exp(d) e_k for every country in A, for k = area, yield, or both at once. Jacobian: exp(d |A|), or
        exp(2 d |A|) when both move. It replaces v11's ``spread_move`` (same idea, one outcome at a time, scaled by 1 - w).
The set A: a country's data carry information I_k on ln m_k (from the pilot run); per proposal a reference value v is drawn from SHARE and
each country enters A with probability 1 / (1 + m_sd_k^2 v I_k) (pilot spread). Barely informed countries then move with the parameter and
strongly informed ones stay. The probabilities use pilot numbers only, never the current state, so forward and backward moves draw A with the
same probability and it cancels. Jump sizes come from fixed lists, drawn independently of the state, for the same reason.
Then, as in v11: (m_sd_area, m_sd_yield, r_m, nu_m) with lam integrated out, lam from its exact conditional, and R and SPREAD given lam.
Exact check: check_redraw_corr2.py.
"""

import importlib.util

from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("joint_model_corr", Path(__file__).resolve().parent / "joint_model_corr.py")
_c = importlib.util.module_from_spec(_spec)  # a private copy: the two names set on it at the end do not reach v11
_spec.loader.exec_module(_c)  # type: ignore[union-attr]

PANEL, YEARS, KNOTS, SAMPLE, LOW_RANK, KINDS = _c.PANEL, _c.YEARS, _c.KNOTS, _c.SAMPLE, _c.LOW_RANK, _c.KINDS
_VAR, _ROTATE = _c._VAR, _c._ROTATE
basis, load, design, level_weights, response, convergence = _c.basis, _c.load, _c.design, _c.level_weights, _c.response, _c.convergence
effects, loglik, start_tune, pilot, build = _c.effects, _c.loglik, _c.start_tune, _c.pilot, _c.build
R_LO, R_HI, SD_PRIOR, FIXED, NAMES, KEY, has_curves = _c.R_LO, _c.R_HI, _c.SD_PRIOR, _c.FIXED, _c.NAMES, _c.KEY, _c.has_curves
_tuning = _c.tuning


def tuning(post, data: dict, fixed: dict | None = None) -> dict:
    """v11's coordinates, plus per country and outcome the information of its own data on ln m (``info``) and the pilot spreads (``s``)."""
    out = _tuning(post, data, fixed)
    bases, nc = design(data["x"])[0], len(data["iso"])

    def flat(n: str) -> np.ndarray:
        return post[n].to_numpy().reshape(-1, *post[n].shape[2:])

    kappa, info = flat("kappa")[:, None], np.zeros((nc, 2))
    for k, o in enumerate(KINDS):
        u, sigma, mult = flat(f"u_{o}"), flat(f"sigma_{o}"), np.exp(np.minimum(flat(f"ln_m_{o}"), 50.0))
        f = u @ (bases[k][0] @ _ROTATE).T - kappa * (u @ (bases[k][1] @ _ROTATE).T)
        for c in range(nc):
            g = f[:, data["idx"] == c]
            info[c, k] = np.median(((g - g.mean(1, keepdims=True)) ** 2).sum(1) * (mult[:, c] / sigma[:, c]) ** 2)
    s = [float(fixed[f"m_sd_{o}"]) if fixed is not None else float(np.median(flat(f"m_sd_{o}"))) for o in KINDS]
    return out | {"info": info, "s": np.array(s)}


class Redraw(_c.Redraw):
    """v11b's block (module docstring). Extra flags for check_redraw_corr2.py: PAIR, RMOVE, SPREADS (which spread moves), COMMON (the
    scale step moves both spreads by the same amount)."""

    stats_dtypes_shapes = {n: (np.float64, []) for n in ("redrawn", "nu_m_moved", "spread_moved", "pair_moved", "r_moved")}
    SHARE = (1.0, 0.3, 0.1, 0.03)  # v: the reference share of the prior variance left free, 1 (r_m = 0) to 0.03 (r_m = 0.985)
    R_JUMPS, SD_JUMPS, R_STEPS, SD_STEPS = (0.1, 0.4, 1.5), (0.03, 0.1, 0.3, 0.8), 6, 4
    PAIR, RMOVE, COMMON = True, True, False
    SPREADS: tuple[tuple[int, ...], ...] = ((0,), (1,), (0, 1))

    def __init__(self, vars, data: dict, y: np.ndarray, tune_: dict, **kw):
        super().__init__(vars, data, y, tune_, **kw)
        self.info = np.asarray(tune_.get("info", np.ones((len(self.first), 2))))
        self.s_ref = np.asarray(tune_.get("s", np.full(2, 0.7)))

    def free_set(self, ks: tuple[int, ...]) -> np.ndarray:
        v = self.rng.choice(self.SHARE)
        info = sum(self.s_ref[k] ** 2 * self.info[:, k] for k in ks)
        return self.rng.uniform(size=len(self.first)) < 1 / (1 + v * info)

    def both_ll(self, parts: list, la: np.ndarray, ly: np.ndarray, nu: float, rho: float) -> np.ndarray:
        """ln likelihood of each country's rows as a function of both ln m (country x candidate, same shape)."""
        ra, ry = (p["rest"][:, None] - p["unit"][:, None] * np.exp(np.minimum(x, 50.0))[self.idx] for p, x in zip(parts, (la, ly), strict=True))
        ll = np.add.reduceat(np.log1p((ra**2 - 2 * rho * ra * ry + ry**2) / (1 - rho**2) / nu), self.first, axis=0) * (-(nu + 2) / 2)
        out = np.zeros(la.shape, bool)
        for p, x in zip(parts, (la, ly), strict=True):
            out |= np.abs(x + (p["size"] - p["knee"])[:, None]) > self.TOP
        return np.where(out, -np.inf, ll)

    def pair_move(self, parts: list, ln_m: list, th: np.ndarray, lam: np.ndarray, nu: float, rho: float) -> float:
        s, r, _ = self.natural_scales(th)
        n, root, taken = len(lam), np.sqrt(lam), []
        mids, width = (self.CELLS[:-1] + self.CELLS[1:]) / 2, self.CELLS[1] - self.CELLS[0]
        for sign in (1.0, -1.0):
            za, zy = ((ln_m[k] - parts[k]["prior"]) / (s[k] * root) for k in (0, 1))
            now, hold = (za + sign * zy) / np.sqrt(2), (za - sign * zy) / np.sqrt(2)
            unit = {"prior": np.zeros(n), "m_sd": np.full(n, np.sqrt(1 + sign * r))}

            def place(v: np.ndarray, hold=hold, sign=sign) -> tuple[np.ndarray, np.ndarray]:
                a, y = (v + hold[:, None]) / np.sqrt(2), sign * (v - hold[:, None]) / np.sqrt(2)
                return parts[0]["prior"][:, None] + (s[0] * root)[:, None] * a, parts[1]["prior"][:, None] + (s[1] * root)[:, None] * y

            def dens(v: np.ndarray, place=place, sign=sign) -> np.ndarray:
                return self.both_ll(parts, *place(v), nu, rho) - 0.5 * v**2 / (1 + sign * r)

            sd = unit["m_sd"][:, None]
            lp = dens(sd * np.broadcast_to(mids, (n, len(mids))))
            fine_lo, fine_step = mids[np.argmax(lp, axis=1)] - 1.5 * width, 3 * width / self.FINE
            lpf = dens(sd * (fine_lo[:, None] + fine_step * (np.arange(self.FINE) + 0.5)))
            grids = [(np.full(n, self.CELLS[0]), width, lp), (fine_lo, fine_step, lpf)]
            kind = self.rng.choice(3, size=n, p=[(1 - self.TAIL) / 2, (1 - self.TAIL) / 2, self.TAIL])
            new = unit["m_sd"] * self.rng.standard_cauchy(n)
            for j, (lo, step, g) in enumerate(grids):
                cum = np.cumsum(np.exp(g - g.max(1, keepdims=True)), axis=1)
                pick = np.minimum((cum < self.rng.uniform(size=n)[:, None] * cum[:, -1:]).sum(1), g.shape[1] - 1)
                new = np.where(kind == j, unit["m_sd"] * (lo + step * (pick + self.rng.uniform(size=n))), new)
            d = dens(np.column_stack([now, new]))
            go = np.log(self.rng.uniform(size=n)) < d[:, 1] - d[:, 0] + self.log_q(now, unit, grids) - self.log_q(new, unit, grids)
            a, y = place(np.where(go, new, now)[:, None])
            ln_m[0], ln_m[1] = np.where(go, a[:, 0], ln_m[0]), np.where(go, y[:, 0], ln_m[1])
            taken.append(go.mean())
        return float(np.mean(taken))

    def joint(self, parts: list, ln_m: list, th: np.ndarray, lam: np.ndarray, nu: float, rho: float) -> float:
        """ln target of (both multipliers, spreads, r_m) given lam and nu_m, in the coordinates (ln m, ln spreads, r_m's interval coordinate)."""
        e = np.column_stack([ln_m[k] - parts[k]["prior"] for k in (0, 1)])
        r = self.natural_scales(th)[1]
        pr = -len(lam) * (th[0] + th[1] + 0.5 * np.log(1 - r**2)) - 0.5 * (self.mahalanobis(th, e) / lam).sum()
        pr += -0.5 * (((th[:2] - SD_PRIOR[0]) / SD_PRIOR[1]) ** 2).sum() + sum(_c._sig_log(th[2]))
        return float(pr + self.both_ll(parts, ln_m[0][:, None], ln_m[1][:, None], nu, rho).sum())

    def linked_moves(self, parts: list, ln_m: list, th: np.ndarray, lam: np.ndarray, nu: float, rho: float) -> tuple[np.ndarray, list, list]:
        """R and SPREAD moves; updates ln_m; returns the scale coordinates and the two acceptance records."""
        cur = self.joint(parts, ln_m, th, lam, nu, rho)
        plan = [("r", (k,)) for k in (0, 1) for _ in range(self.R_STEPS) if self.RMOVE]
        plan += [("s", ks) for ks in self.SPREADS for _ in range(self.SD_STEPS) if self.SPREAD]
        record: dict = {"r": [], "s": []}
        for what, ks in plan:
            free, new_m, new = self.free_set(ks), list(ln_m), th.copy()
            if what == "r":
                k, o = ks[0], 1 - ks[0]
                new[2] += self.rng.choice(self.R_JUMPS) * self.rng.normal()
                if abs(new[2]) > 30:  # 1 - r^2 is then at its bound to machine precision; the prior weight out there is below 1e-12
                    record["r"].append(0.0)
                    continue
                s, r, _ = self.natural_scales(th)
                r2 = self.natural_scales(new)[1]
                c = np.sqrt((1 - r2**2) / (1 - r**2))
                tie = s[k] / s[o] * (ln_m[o] - parts[o]["prior"])  # s_k sqrt(lam) z_o
                e = ln_m[k] - parts[k]["prior"]
                new_m[k] = np.where(free, parts[k]["prior"] + r2 * tie + c * (e - r * tie), ln_m[k])
                jac = free.sum() * np.log(c)
            else:
                d = self.rng.choice(self.SD_JUMPS) * self.rng.normal()
                for k in ks:
                    new[k] += d
                    new_m[k] = np.where(free, parts[k]["prior"] + np.exp(d) * (ln_m[k] - parts[k]["prior"]), ln_m[k])
                jac = len(ks) * free.sum() * d
            val = self.joint(parts, new_m, new, lam, nu, rho)
            go = bool(np.isfinite(val) and np.log(self.rng.uniform()) < val - cur + jac)
            if go:
                ln_m[:], th, cur = new_m, new, val
            record[what].append(float(go))
        return th, record["r"], record["s"]

    def scale_step(self, th: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, list[float]]:
        if not self.COMMON:
            return super().scale_step(th, e)
        f_now, moved = self.collapsed(th, e), []  # case J of the check: both spreads by the same amount
        for _ in range(self.SCALE_STEPS):
            new = th + np.array([1.0, 1.0, 0.0, 0.0]) * self.JUMPS[0] * self.rng.normal()
            f_new = self.collapsed(new, e)
            go = bool(np.log(self.rng.uniform()) < f_new - f_now)
            th, f_now = (new, f_new) if go else (th, f_now)
            moved.append(float(go))
        return th, moved

    def step(self, point):
        q = dict(point)
        nu, rho = 1 + np.exp(q["nu_1_log__"]), -0.95 + 1.9 / (1 + np.exp(-q["rho_interval__"]))
        th, lam = self.theta(q), np.exp(q["lam_log__"])
        parts = [self._natural(q, k) for k in (0, 1)]
        ln_m = [self.to_ln_m(q[f"m_raw_{o}"], p) for o, p in zip(KINDS, parts, strict=True)]
        taken = [self.redraw(parts, ln_m, k, th, lam, nu, rho) for k in ((0, 1) if self.ONLY is None else (self.ONLY,))]
        pair = self.pair_move(parts, ln_m, th, lam, nu, rho) if self.PAIR else 0.0
        moved, r_acc, s_acc = [], [], []
        if self.SCALES:
            e = np.column_stack([ln_m[k] - parts[k]["prior"] for k in (0, 1)])
            if self.fixed is None:
                th, moved = self.scale_step(th, e)
            if self.LAM:
                v = self.natural_scales(th)[2]
                lam = 1 / self.rng.gamma((v + 2) / 2, 2 / (v + self.mahalanobis(th, e)))
            if self.fixed is None:
                th, r_acc, s_acc = self.linked_moves(parts, ln_m, th, lam, nu, rho)
            self._put(q, th)
            q["lam_log__"] = np.log(lam)
            parts = [self._natural(q, k) for k in (0, 1)]
        for k, o in enumerate(KINDS):
            q[f"m_raw_{o}"] = self.to_raw(ln_m[k], parts[k])
        values = (np.mean(taken), np.mean(moved) if moved else 0.0, np.mean(s_acc) if s_acc else 0.0, pair, np.mean(r_acc) if r_acc else 0.0)
        return q, [dict(zip(self.stats_dtypes_shapes, (float(v) for v in values), strict=True))]


_c.Redraw, _c.tuning = Redraw, tuning  # v11's ``sample`` then runs with this block and these coordinates
sample = _c.sample
