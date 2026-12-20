"""
v10 (16 Dec, Jan: fix 1 approved after the v9b real-data fits failed on the spread): one country multiplier shared by area and yield.

Everything is as in v9b (joint_model_heavy.py) except the multiplier:
    g_k = m[c] * f_k(x_k) + (long_k + longirr_k * irr_z[c]) * D[c,t]      (v9b: m_k[c], one per outcome)
    ln m[c] ~ t(nu_m, cov @ beta, m_sd): one beta (aridity, irrigated share), one spread m_sd and one tail nu_m, learned from both outcomes.
Reason: in v9b the area spread mixed badly wherever area carried little drought signal (m_sd_area r-hat 1.04-1.15), because barely
informed multipliers and their spread can only move together in small steps. With one multiplier the spread is fixed by the outcome with
signal (yield), which mixed well in v9b. Cost: a country strong in yield is strong in area in the same proportion; f_area and f_yield stay
separate curves, so the typical area/yield split of the loss is still free.

Placebo (fix 2, also approved): ``fixed = {"m_sd": ..., "nu_m": ...}`` holds the spread and the tail at given values (the main fit's
posterior medians, not its full posterior); lam is still drawn per country from its exact conditional given them.

No-drought fit (all hazards 0): the multipliers, the curves and the dryness terms do not enter the density at all, so the model leaves
them out (exact: the posterior of everything else is unchanged); stored as mult 1, curves 0, dryness 0, bend NaN.

Sampler coordinates as in v9b, with the size of the two curves taken together: size(u) = sqrt(u_area' G_area u_area +
u_yield' G_yield u_yield + floor^2), phi = ln m + ln size - ref, and per country one w and one knee.
"""

import importlib.util

from pathlib import Path

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from pymc.step_methods.compound import BlockedStep, StepMethodState

_spec = importlib.util.spec_from_file_location("joint_model_heavy", Path(__file__).resolve().parent / "joint_model_heavy.py")
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)  # type: ignore[union-attr]

# unchanged from v9b
PANEL, YEARS, KNOTS, SAMPLE, LOW_RANK, KINDS = _h.PANEL, _h.YEARS, _h.KNOTS, _h.SAMPLE, _h.LOW_RANK, _h.KINDS
_VAR, _ROTATE = _h._VAR, _h._ROTATE
basis, load, design, level_weights, response, convergence = _h.basis, _h.load, _h.design, _h.level_weights, _h.response, _h.convergence
_unconstrained, curvature, metric, _gram, effects, loglik = _h._unconstrained, _h.curvature, _h.metric, _h._gram, _h.effects, _h.loglik

SHARED = ("mult", "beta_m", "m_sd", "nu_m", "lam")  # stored once, and under each outcome's v9b name (mult_area, mult_yield, ...)
PER = ("a", "year", "sigma", "coef", "long", "bend", "tau")


def has_curves(data: dict) -> bool:
    return bool(np.any(data["x"] != 0))


def build(data: dict, y: np.ndarray | None = None, tune: dict | None = None, heavy: bool = True, fixed: dict | None = None) -> pm.Model:
    """As v9b's ``build``; ``tune`` only changes the sampler's coordinates. ``fixed``: spread and tail held at given values (placebo)."""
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
            beta = pm.Normal("beta_m", 0, 0.5, shape=2)  # aridity, irrigated share
            if fixed is None:
                m_sd0 = pm.LogNormal("m_sd", np.log(0.7), 0.6)
            else:
                m_sd0 = pt.constant(float(fixed["m_sd"]))
            if heavy:
                nu_m = pm.Deterministic("nu_m", 1.0 + pm.Gamma("nu_m_1", 2, 0.1)) if fixed is None else pt.constant(float(fixed["nu_m"]))
                lam = pm.InverseGamma("lam", nu_m / 2, nu_m / 2, shape=nc, initval=np.ones(nc))
                m_sd = m_sd0 * pt.sqrt(lam)
            else:
                m_sd = m_sd0
            coefs, sq = [], 0.0
            for k, kind in enumerate(KINDS):
                bend = pm.LogNormal(f"bend_{kind}", np.log(0.03), 0.8)
                u = pm.Normal(f"u_{kind}", 0, pt.sqrt(bend**2 + _VAR), shape=len(_VAR), initval=np.zeros(len(_VAR)))
                coefs.append(pm.Deterministic(f"coef_{kind}", pt.dot(_ROTATE, u)))
                sq = sq + (u * pt.dot(tune["gram"][k], u)).sum()
            size = 0.5 * pt.log(sq + tune["floor"] ** 2) - tune["ref"]
            mid, wk, knee = pt.dot(cov, beta) + size, tune["w"], tune["knee"]
            raw = pm.Normal("m_raw", wk * mid, m_sd**wk, shape=nc)
            v = mid + m_sd ** (1 - wk) * (raw - wk * mid)  # ~ Normal(mid, m_sd)
            soft = pt.softplus(v - knee)
            phi = knee + pt.log(soft)
            slope = -pt.softplus(knee - v) - pt.log(soft)
            pm.Potential("m_prior", (0.5 * ((v - mid) ** 2 - (phi - mid) ** 2) / m_sd**2 + slope).sum())
            ln_m = pm.Deterministic("ln_m", phi - size)  # ~ t(nu_m, cov @ beta, m_sd)
            mult = pm.Deterministic("mult", pm.math.exp(ln_m))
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
                lng = pm.Normal(f"long_{kind}", 0, 0.05, shape=2)
                fnow = mult[idx] * pt.dot(b0, coefs[k]) + (lng[0] + lng[1] * cov[idx, 1]) * dry[:, 0]
                flag = mult[idx] * pt.dot(blag, coefs[k]) + (lng[0] + lng[1] * cov[idx, 1]) * dry[:, 1]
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


KEY = ["nu", "rho", "kappa", "beta_m", "m_sd", "nu_m"] + [f"{n}_{k}" for k in KINDS for n in ("coef", "bend", "long", "tau", "a_sd", "s_m", "s_sd")]


def pilot(model: pm.Model, seed: int):
    """Short nutpie run: the posterior, and the last draw of each chain as a starting point."""
    with model:
        idata = pm.sample(chains=4, draws=150, tune=500, target_accept=0.9, random_seed=seed, nuts_sampler="nutpie", nuts_sampler_kwargs=dict(LOW_RANK), progressbar=False)  # fmt: skip
    post = idata.posterior
    return post, [{rv.name: post[rv.name].to_numpy()[chain, -1] for rv in model.free_RVs} for chain in range(4)]


def start_tune(data: dict, y: np.ndarray) -> dict:
    nc, level = len(data["iso"]), level_weights(data, y)
    return {"w": np.full(nc, 0.5), "knee": np.full(nc, 3.0), "gram": [_gram(data, k, level[k]) for k in range(2)], "floor": 0.01, "ref": float(np.log(0.03))}


def tuning(post, data: dict, fixed: dict | None = None) -> dict:
    """Coordinates for the main run from pilot draws: as v9b, with one multiplier and the two curves' sizes taken together."""
    def flat(n: str) -> np.ndarray:
        return post[n].to_numpy().reshape(-1, *post[n].shape[2:])

    bases, nc = design(data["x"])[0], len(data["iso"])
    ln_m, beta, kappa = flat("ln_m"), flat("beta_m"), flat("kappa")
    m_sd = flat("m_sd") if fixed is None else np.full(len(ln_m), float(fixed["m_sd"]))
    w = np.clip(1 - (ln_m - beta @ data["cov"].T).var(0) / (m_sd**2).mean(), 0, 1)
    grams, us, sigmas = [], [], []
    for k, kind in enumerate(KINDS):
        u, sigma = flat(f"u_{kind}"), flat(f"sigma_{kind}")
        weight = w * np.exp(2 * ln_m.mean(0)) / (sigma**2).mean(0)
        grams.append(_gram(data, k, weight if weight.sum() > 0 else np.ones(nc)))
        us.append(u)
        sigmas.append(sigma)
    floor = float(np.sqrt(sum(np.trace(g @ np.cov(u.T)) for g, u in zip(grams, us, strict=True))))
    floor = floor if floor > 0 else 0.01
    size = 0.5 * np.log(sum((u @ g * u).sum(1) for g, u in zip(grams, us, strict=True)) + floor**2)
    info = np.zeros(nc)  # on the effect size in units of exp(phi), summed over both outcomes
    for k in range(2):
        f = us[k] @ (bases[k][0] @ _ROTATE).T - kappa[:, None] * (us[k] @ (bases[k][1] @ _ROTATE).T)
        for c in range(nc):
            g = f[:, data["idx"] == c]
            info[c] += (((g - g.mean(1, keepdims=True)) ** 2).sum(1) / np.exp(2 * (size - size.mean())) / sigmas[k][:, c] ** 2).mean()
    knee = np.clip(-0.5 * np.log(np.maximum(info, 1e-12)) - np.log(m_sd.mean()), -3, 8)
    return {"w": w, "knee": knee, "gram": grams, "floor": floor, "ref": float(size.mean())}


class Redraw(BlockedStep):
    """
    v9b's redraw for the one shared multiplier: each country's ln m from its conditional given everything else, with both outcomes in the
    density (bivariate t per row); proposal the mixture of coarse grid, fine grid and Cauchy tail, Metropolis-corrected. Then, unless
    ``fixed``, (m_sd, nu_m) by v9b's ``scale_step`` with lam integrated out (unchanged; checked in check_heavy.py), then lam from its exact
    conditional. With ``fixed`` only lam is drawn, given the fixed spread and tail.
    """

    name = "redraw"
    stats_dtypes_shapes = {"redrawn": (np.float64, []), "nu_m_moved": (np.float64, [])}
    TAIL, FINE = _h.Redraw.TAIL, _h.Redraw.FINE
    CELLS = _h.Redraw.CELLS
    SCALES = True  # switched off only in check_redraw_shared.py (case A)
    TOP = 700.0  # largest |ln m + size - knee| the sampler's coordinate can hold (float64: about 709 above, 745 below); see ``density``
    scale_step = _h.Redraw.scale_step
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
        self.rng = np.random.default_rng(rng)

    def scales(self, q: dict) -> tuple[float, float]:
        if self.fixed is not None:
            return float(self.fixed["m_sd"]), float(self.fixed["nu_m"])
        return float(np.exp(q["m_sd_log__"])), float(1 + np.exp(q["nu_m_1_log__"]))

    def _natural(self, q: dict) -> dict:
        """Mean without the multiplier part and the curve part per unit of multiplier (rows x outcome, in units of sigma); coordinates."""
        size = 0.5 * np.log(sum(q[f"u_{o}"] @ self.t["gram"][k] @ q[f"u_{o}"] for k, o in enumerate(KINDS)) + self.t["floor"] ** 2) - self.t["ref"]
        prior = self.cov @ q["beta_m"]
        rest, unit = [], []
        for k, o in enumerate(KINDS):
            lng = q[f"long_{o}"][0] + q[f"long_{o}"][1] * self.cov[self.idx, 1]
            sigma = np.exp(q[f"ln_s_{o}"])[self.idx]
            r = self.y[:, k] - q[f"a_{o}"][self.idx] - q[f"year_{o}"][self.yidx] - lng * (self.dry[:, 0] - q["kappa"] * self.dry[:, 1])
            rest.append(r / sigma)
            unit.append((self.bases[k][0] - q["kappa"] * self.bases[k][1]) @ q[f"u_{o}"] / sigma)
        m_sd0, _ = self.scales(q)
        return {
            "rest": np.column_stack(rest), "unit": np.column_stack(unit), "prior": prior, "mid": prior + size, "size": size,
            "m_sd": m_sd0 * np.exp(0.5 * q["lam_log__"]), "m_sd0": m_sd0, "w": self.t["w"], "knee": self.t["knee"],
        }  # fmt: skip

    def density(self, ln_m: np.ndarray, p: dict, nu: float, rho: float) -> np.ndarray:
        """ln conditional density of ln m (up to a constant), country x candidate; both outcomes of every row."""
        e = np.exp(np.minimum(ln_m, 50.0))[self.idx]
        ra = p["rest"][:, :1] - p["unit"][:, :1] * e
        ry = p["rest"][:, 1:] - p["unit"][:, 1:] * e
        z = (ra**2 - 2 * rho * ra * ry + ry**2) / (1 - rho**2)
        ll = np.add.reduceat(np.log1p(z / nu), self.first, axis=0) * (-(nu + 2) / 2)
        out = ll - 0.5 * ((ln_m - p["prior"][:, None]) / p["m_sd"][:, None]) ** 2
        # the sampler's coordinate m_raw cannot hold ln m + size - knee beyond about +709 (linear in m above the knee: overflow) or below
        # about -745 (log softplus in the model underflows to -inf): the model as sampled has no mass there, so the redraw must not propose it
        # (exact check C/F, 16 Dec: a barely informed country with a huge per-country scale went to ln m -1890 and stuck at -inf). The mass
        # cut off is below 1e-5 even for a t prior with 2 degrees of freedom.
        a = ln_m + p["size"] - p["knee"][:, None]
        return np.where(np.abs(a) > self.TOP, -np.inf, out)

    def log_q(self, x: np.ndarray, p: dict, grids: list) -> np.ndarray:
        u = (x - p["prior"]) / p["m_sd"]
        cauchy = np.log(self.TAIL) - np.log(np.pi * p["m_sd"]) - np.log1p(u**2)
        parts = [np.log((1 - self.TAIL) / 2) + self.log_grid(x, p, *g) for g in grids]
        return np.logaddexp(np.logaddexp(parts[0], parts[1]), cauchy)

    def step(self, point):
        q = dict(point)
        nu, rho = 1 + np.exp(q["nu_1_log__"]), -0.95 + 1.9 / (1 + np.exp(-q["rho_interval__"]))
        p = self._natural(q)
        now = self.to_ln_m(q["m_raw"], p)
        n = len(self.first)
        mids = (self.CELLS[:-1] + self.CELLS[1:]) / 2
        width = self.CELLS[1] - self.CELLS[0]
        lp = self.density(p["prior"][:, None] + p["m_sd"][:, None] * mids, p, nu, rho)
        fine_lo = mids[np.argmax(lp, axis=1)] - 1.5 * width
        fine_step = 3 * width / self.FINE
        lpf = self.density(p["prior"][:, None] + p["m_sd"][:, None] * (fine_lo[:, None] + fine_step * (np.arange(self.FINE) + 0.5)), p, nu, rho)
        grids = [(np.full(n, self.CELLS[0]), width, lp), (fine_lo, fine_step, lpf)]
        new = np.empty(n)
        kind = self.rng.choice(3, size=n, p=[(1 - self.TAIL) / 2, (1 - self.TAIL) / 2, self.TAIL])
        for j, (lo, step, g) in enumerate(grids):
            cum = np.cumsum(np.exp(g - g.max(1, keepdims=True)), axis=1)
            pick = np.minimum((cum < self.rng.uniform(size=n)[:, None] * cum[:, -1:]).sum(1), g.shape[1] - 1)
            draw = p["prior"] + p["m_sd"] * (lo + step * (pick + self.rng.uniform(size=n)))
            new = np.where(kind == j, draw, new)
        new = np.where(kind == 2, p["prior"] + p["m_sd"] * self.rng.standard_cauchy(n), new)
        d = self.density(np.column_stack([now, new]), p, nu, rho)
        ratio = d[:, 1] - d[:, 0] + self.log_q(now, p, grids) - self.log_q(new, p, grids)
        go = np.log(self.rng.uniform(size=n)) < ratio
        ln_m = np.where(go, new, now)
        moved: list[float] = []
        if self.SCALES:
            e = ln_m - p["prior"]
            if self.fixed is None:
                lam, s_now, t_now, moved = self.scale_step(e, float(q["m_sd_log__"]), float(q["nu_m_1_log__"]), self.rng)
                q["m_sd_log__"] = np.asarray(s_now, dtype=np.asarray(q["m_sd_log__"]).dtype)
                q["nu_m_1_log__"] = np.asarray(t_now, dtype=np.asarray(q["nu_m_1_log__"]).dtype)
            else:
                m_sd0, nu_m = self.scales(q)
                lam = 1 / self.rng.gamma((nu_m + 1) / 2, 2 / (nu_m + e**2 / m_sd0**2))
            q["lam_log__"] = np.log(lam)
            p = self._natural(q)
        q["m_raw"] = self.to_raw(ln_m, p)  # the coordinate of ln m for the current lam (ln m itself unchanged)
        return q, [{"redrawn": float(go.mean()), "nu_m_moved": float(np.mean(moved)) if moved else 0.0}]


def sample(data: dict, y: np.ndarray | None = None, keep: int = 1000, seed: int = 1, fixed: dict | None = None, **kw) -> dict:
    """As v9b's ``sample``. Without curves (no-drought fit) plain nutpie on what is left. Output also carries v9b's per-outcome names."""
    import arviz as az

    opts = {**SAMPLE, **kw}
    ta = opts.pop("target_accept")
    curves = has_curves(data)
    if curves:
        tune = tuning(pilot(build(data, y, heavy=False, fixed=fixed), seed)[0], data, fixed)
        model = build(data, y, tune, fixed=fixed)
        post, starts = pilot(model, seed + 500)
        gibbs = [model.rvs_to_values[model[n]] for n in (("lam", "nu_m_1", "m_sd") if fixed is None else ("lam",))]
        hmc = [v for v in model.value_vars if v.name not in {g.name for g in gibbs}]
        cov = metric(curvature(model, _unconstrained(model, post, [(j % 4, 149 - 12 * (j // 4)) for j in range(12)]), hmc)[0])
        with model:
            step = pm.NUTS(vars=hmc, scaling=cov, is_cov=True, target_accept=ta)
            hop = Redraw([model.rvs_to_values[model["m_raw"]], *gibbs], data, data["y"] if y is None else y, tune, fixed=fixed)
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

    out = {v: get(v) for v in ("nu", "rho", "kappa", *(f"{m}_{k}" for k in KINDS for m in ("a", "year", "sigma", "tau")))}
    m = len(pick)
    nc = len(data["iso"])
    nk = len(KNOTS) - 1
    for k in KINDS:
        out[f"coef_{k}"] = get(f"coef_{k}") if curves else np.zeros((m, nk))
        out[f"long_{k}"] = get(f"long_{k}") if curves else np.zeros((m, 2))
        out[f"bend_{k}"] = get(f"bend_{k}") if curves else np.full(m, np.nan)
    out["mult"] = get("mult") if curves else np.ones((m, nc))
    out["beta_m"] = get("beta_m") if curves else np.zeros((m, 2))
    out["lam"] = get("lam") if curves else np.ones((m, nc))
    if curves and fixed is None:
        out["m_sd"], out["nu_m"] = get("m_sd"), get("nu_m")
    else:
        out["m_sd"] = np.full(m, float(fixed["m_sd"]) if fixed else np.nan)
        out["nu_m"] = np.full(m, float(fixed["nu_m"]) if fixed else np.nan)
    for k in KINDS:  # v9b names, so that fit.py, simulate.py and the tables read v10 unchanged
        for name, src in (("mult", "mult"), ("beta", "beta_m"), ("m_sd", "m_sd"), ("nu_m", "nu_m"), ("lam", "lam")):
            out[f"{name}_{k}"] = out[src]
    s = az.summary(idata, var_names=[v for v in KEY if v in post], round_to="none")
    out["rhat"], out["worst"] = np.array(float(s["r_hat"].max())), np.array(str(s["r_hat"].astype(float).idxmax()))
    out["ess"] = np.array(float(s["ess_bulk"].min()))
    full = az.summary(idata, round_to="none")
    r_all = full["r_hat"].astype(float)
    out["rhat_all"], out["worst_all"] = np.array(float(r_all.max())), np.array(str(r_all.idxmax()))
    out["n_above"], out["ess_all"] = np.array(int((r_all > 1.01).sum())), np.array(float(full["ess_bulk"].astype(float).min()))
    r_sd = float(s.loc["m_sd", "r_hat"]) if "m_sd" in s.index else np.nan
    out["m_sd_rhat"] = np.array([r_sd, r_sd])
    out["centred"], out["knee"] = (tune["w"], tune["knee"]) if curves else (np.zeros(nc), np.zeros(nc))
    out["divergences"] = np.array(int(idata.sample_stats["diverging"].sum()))
    st = idata.sample_stats
    out["redrawn"] = np.array(float(st["redrawn"].mean())) if "redrawn" in st else np.array(np.nan)
    out["nu_m_moved"] = np.array(float(st["nu_m_moved"].mean())) if "nu_m_moved" in st else np.array(np.nan)
    out["steps"] = st["n_steps"].mean("draw").to_numpy().round() if "n_steps" in st else np.zeros(opts["chains"])
    out["div_chain"] = st["diverging"].sum("draw").to_numpy()
    return out
