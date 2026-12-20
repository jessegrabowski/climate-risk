"""
Task 13c, steps 2-3: one joint model of cereal area and yield deviations on drought, all countries in one fit.

Outcomes, country c, harvest year t (ln deviations from the mean of the previous five years): y = (d_area, d_yield).
    (y_area, y_yield) ~ bivariate StudentT(nu, mean, scales sigma_area[c], sigma_yield[c], correlation rho)
    mean_k = a_k[c] + year_k[t] + g_k[c,t] - kappa * mean(g_k[c,t-1 .. t-5])
    g_k    = m_k[c] * f_k(x_k) + (long_k + longirr_k * irr_z[c]) * D[c,t]
    x_area = SPEI-3 at sowing, x_yield = SPEI from sowing to harvest, D = max(0, -SPEI-24 at sowing) (multi-year dryness)
    f_k    = one flexible curve: values at the knots (every 0.25 from -2.5 to -1, every 0.5 elsewhere) joined by straight lines, f_k(0) = 0.
             Step between neighbouring knots ~ Normal(step of the trend, bend_k * sqrt(distance / 0.5)). The trend is a straight line on
             the wet side and a line plus a square on the dry side (slope_k: dry line, wet line, dry square). It only matters where data
             run out: 11 of 6,245 rows are below -2.5 and 2 below -3.
    ln m_k[c] = arid_k * arid_z[c] + irr_k * irr_z[c] + country effect (Normal, mean zero), so f_k is the response of the typical country
             (covariates are centred over the countries in the fit)
Structures tried before (simulations only): v1 a penalised spline (rounded off a sharp threshold); v2 the spline plus a logistic failure
step (the split between the two was not identified when the truth was smooth: r-hat up to 1.44); v3 this curve with steps centred on zero
(20-25% too small at SPEI -3 for smooth truths); v4 a straight trend on both sides (no better there, and too sure of it). Country and year effects are written
centred, with log-normal priors on their spreads that stay off zero: with ~36 years per country the data fix them well, and the
non-centred form mixed badly (m_sd r-hat 1.23 in v2).
kappa: the outcome is a deviation from the past five harvests, which past droughts lowered too; kappa = 1 if that is fully so, 0 if the
baseline is untouched. By the definition of the outcome it is 1 up to errors in the hazard, hence the prior Normal(1, 0.25); with the
earlier prior Normal(0, 0.5) two chains on real data settled at -3.2 with droughts raising yields (v7). g is the drought-attributable part (ln; 0 = normal weather). Every piece has a prior centred on no effect.
Because the two errors share one Student-t, production (area + yield) is Student-t with the same nu and
scale^2 = sigma_area^2 + sigma_yield^2 + 2 rho sigma_area sigma_yield; this gives an exact density for production, the B3 outcome.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pymc as pm
import pytensor.tensor as pt

from pymc.step_methods.compound import BlockedStep, StepMethodState
from scipy.special import gammaln

PANEL = Path("data/processed/drought_structure/panel.parquet")
YEARS = (1986, 2024)
KNOTS = np.array([-3.5, -3, -2.5, -2.25, -2, -1.75, -1.5, -1.25, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5])
SAMPLE = {"chains": 4, "draws": 1000, "tune": 1000, "target_accept": 0.95}
LOW_RANK = {"adaptation": "low_rank"}  # the curve level and the country multipliers are correlated
KINDS = ("area", "yield")


_ORIGIN = int(np.flatnonzero(KNOTS == 0)[0])
_GAP = np.sqrt(np.diff(KNOTS) / 0.5)
_DRY = KNOTS[:-1] < 0
_TREND_SD = np.array([0.1, 0.1, 0.05])  # prior of the trend slopes
_TREND = np.column_stack([np.diff(KNOTS) * _DRY, np.diff(KNOTS) * ~_DRY, np.diff(KNOTS**2) * _DRY])  # steps of x (dry), x (wet), x^2 (dry)

_VAR, _Q = np.linalg.eigh((_TREND * _TREND_SD / _GAP[:, None]) @ (_TREND * _TREND_SD / _GAP[:, None]).T)
_VAR = np.maximum(_VAR, 0)
_ROTATE = _GAP[:, None] * _Q  # steps = _ROTATE @ u


def basis(x: np.ndarray) -> np.ndarray:
    """Columns: one per step between neighbouring knots, so that f = basis @ steps is linear between knots and 0 at x = 0."""
    x = np.clip(np.asarray(x, float), KNOTS[0], KNOTS[-1])
    lo, hi = KNOTS[:-1], KNOTS[1:]
    up = np.clip((x[..., None] - lo) / (hi - lo), 0, 1)  # share of each step climbed from the left end to x
    return up - (np.arange(len(lo)) < _ORIGIN)


def load(version: str = "crop", shift: int = 0, years: tuple[int, int] = YEARS) -> dict:
    """Arrays for the model. ``shift`` = 1 uses next year's hazards in place of this year's (placebo); rows are then one year fewer."""
    panel = pl.read_parquet(PANEL).sort("ISO", "year")
    cols = [f"{c}_{version}" for c in ("pre", "grow", "long")]
    wide = {c: panel.pivot(on="year", index="ISO", values=c, aggregate_function="first").sort("ISO") for c in cols}
    iso_all = wide[cols[0]]["ISO"].to_list()
    yrs = [int(y) for y in wide[cols[0]].columns[1:]]
    h = np.stack([wide[c].drop("ISO").to_numpy() for c in cols], axis=-1).astype(float)  # country, year, hazard
    d = panel.filter(pl.col("year").is_between(*years)).drop_nulls(["d_area", "d_yield"])
    ci = np.array([iso_all.index(x) for x in d["ISO"]])
    ti = np.array([yrs.index(y) for y in d["year"]])
    ok = ti + shift < len(yrs)
    stack = np.full((len(ci), 6, 3), np.nan)  # lag 0 (or the placebo year), then lags 1-5
    stack[ok, 0] = h[ci[ok], ti[ok] + shift]
    for k in range(1, 6):
        stack[:, k] = h[ci, ti - k]
    ok &= np.isfinite(stack).all(axis=(1, 2))
    d, stack = d.filter(pl.Series(ok)), stack[ok]
    iso, idx = np.unique(d["ISO"].to_numpy(), return_inverse=True)
    yr, yidx = np.unique(d["year"].to_numpy(), return_inverse=True)
    first = d.group_by("ISO").first().sort("ISO")
    return {
        "rows": d, "iso": iso, "idx": idx, "years": yr, "yidx": yidx, "x": stack,
        "cov": np.column_stack([v - v.mean() for v in (first[c].clip(-3, 3).to_numpy() for c in ("arid_z", "irr_z"))]),
        "y": np.column_stack([d["d_area"].to_numpy(), d["d_yield"].to_numpy()]),
    }  # fmt: skip


def design(x: np.ndarray) -> tuple[list, np.ndarray]:
    """Per outcome the basis at lag 0 and its mean over lags 1-5; dryness D the same way."""
    b = [basis(x[:, :, k]) for k in (0, 1)]
    dry = np.maximum(0.0, -x[:, :, 2])
    return [(v[:, 0], v[:, 1:].mean(axis=1)) for v in b], np.column_stack([dry[:, 0], dry[:, 1:].mean(axis=1)])


def level_weights(data: dict, y: np.ndarray) -> list[np.ndarray]:
    """Per outcome, each country's share of the information on the level of the curve: sum of squared SPEI over the squared spread of y."""
    out = []
    for k in range(2):
        info = np.zeros(len(data["iso"]))
        for c in range(len(info)):
            r = data["idx"] == c
            spread = 1.48 * np.median(np.abs(y[r, k] - np.median(y[r, k]))) + 0.01
            info[c] = (data["x"][r, 0, k] ** 2).sum() / spread**2
        out.append(info / info.sum() if info.sum() > 0 else np.full(len(info), 1 / len(info)))  # no hazard at all: equal weights
    return out


def build(data: dict, y: np.ndarray | None = None, tune: dict | None = None) -> pm.Model:
    """
    ``tune`` only changes the coordinates the sampler works in, never the model or its posterior (checked numerically). ``sample`` sets it
    from a pilot run:
        w (country, outcome): how far a multiplier is sampled centred: 1 = its own data fix it, 0 = it follows the prior.
        knee (country, outcome): ln effect size above which the country's data say more than the prior; ln size is sampled below it and the
            size itself above it, because the posterior is flat in the logarithm on one side and sharp on the other.
        gram, floor, ref: the size of the curve, size(u) = sqrt(u' gram u + floor^2), and its typical ln value.
    The data fix curve x multiplier, not the split between the two. So the sampler works on the ln effect size of each country,
    phi = ln m + ln size(curve) - ref, instead of on ln m: a change of the curve level then leaves every phi alone, and one country with an
    ambiguous single year leaves the curve alone.
    """
    y = data["y"] if y is None else y
    idx, yidx, cov, nc, ny = data["idx"], data["yidx"], data["cov"], len(data["iso"]), len(data["years"])
    bases, dry = design(data["x"])
    tune = start_tune(data, y) if tune is None else tune
    with pm.Model() as model:
        nu = pm.Deterministic("nu", 1.0 + pm.Gamma("nu_1", 2, 0.2))
        rho = pm.Uniform("rho", -0.95, 0.95)
        kappa = pm.Normal("kappa", 1, 0.25)  # 1 by the definition of the outcome: ln value minus the past five years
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
            b0, blag = bases[k]
            beta = pm.Normal(f"beta_{kind}", 0, 0.5, shape=2)  # aridity, irrigated share
            m_sd = pm.LogNormal(f"m_sd_{kind}", np.log(0.7), 0.6)  # spread of the country multipliers (ln); 89% prior range 0.27 to 1.8
            bend = pm.LogNormal(f"bend_{kind}", np.log(0.03), 0.8)
            # prior of the steps with the trend slopes integrated out: independent in the rotated steps u, with variance bend^2 + _VAR
            u = pm.Normal(f"u_{kind}", 0, pt.sqrt(bend**2 + _VAR), shape=len(_VAR), initval=np.zeros(len(_VAR)))
            coef = pm.Deterministic(f"coef_{kind}", pt.dot(_ROTATE, u))
            size = 0.5 * pt.log((u * pt.dot(tune["gram"][k], u)).sum() + tune["floor"][k] ** 2) - tune["ref"][k]
            mid, wk, knee = pt.dot(cov, beta) + size, tune["w"][:, k], tune["knee"][:, k]
            raw = pm.Normal(f"m_raw_{kind}", wk * mid, m_sd**wk, shape=nc)
            v = mid + m_sd ** (1 - wk) * (raw - wk * mid)  # this v is ~ Normal(mid, m_sd)
            soft = pt.softplus(v - knee)
            phi = knee + pt.log(soft)  # = v far below the knee, ln(v - knee) + knee above it
            # turns the density of v into phi ~ Normal(mid, m_sd): new prior minus old prior plus ln |d phi / d v|
            slope = -pt.softplus(knee - v) - pt.log(soft)
            pm.Potential(f"m_prior_{kind}", (0.5 * ((v - mid) ** 2 - (phi - mid) ** 2) / m_sd**2 + slope).sum())
            ln_m = pm.Deterministic(f"ln_m_{kind}", phi - size)  # ~ Normal(cov @ beta, m_sd)
            mult = pm.Deterministic(f"mult_{kind}", pm.math.exp(ln_m))
            lng = pm.Normal(f"long_{kind}", 0, 0.05, shape=2)  # dryness, dryness x irrigated share
            fnow = mult[idx] * pt.dot(b0, coef) + (lng[0] + lng[1] * cov[idx, 1]) * dry[:, 0]
            flag = mult[idx] * pt.dot(blag, coef) + (lng[0] + lng[1] * cov[idx, 1]) * dry[:, 1]
            res.append((y[:, k] - a[idx] - yr[yidx] - fnow + kappa * flag) / sigma[idx])
            scale.append(sigma[idx])
        q = (res[0] ** 2 - 2 * rho * res[0] * res[1] + res[1] ** 2) / (1 - rho**2)
        logp = (
            pt.gammaln((nu + 2) / 2) - pt.gammaln(nu / 2) - pt.log(nu * np.pi) - 0.5 * pt.log(1 - rho**2)
            - pt.log(scale[0]) - pt.log(scale[1]) - (nu + 2) / 2 * pt.log1p(q / nu)
        )  # fmt: skip
        pm.Potential("y", logp.sum())
    return model


NAMES = ["nu", "rho", "kappa"] + [
    f"{n}_{k}" for k in KINDS for n in ("a", "year", "sigma", "coef", "beta", "mult", "long", "bend", "m_sd", "tau")
]
KEY = ["nu", "rho", "kappa"] + [f"{n}_{k}" for k in KINDS for n in ("coef", "bend", "beta", "m_sd", "long", "tau", "a_sd", "s_m", "s_sd")]


def response(p: dict, kind: str, x: np.ndarray) -> np.ndarray:
    """f_k at the points x (one dimension): draws x points."""
    return p[f"coef_{kind}"] @ basis(x).T


def convergence(x: np.ndarray, chains: int = SAMPLE["chains"]) -> tuple[np.ndarray, np.ndarray]:
    """r-hat and bulk effective sample size of derived quantities; x is all draws (chain after chain) x quantities."""
    from arviz_stats.base import array_stats

    v = x.reshape(chains, -1, x.shape[1])
    return array_stats.rhat(v, chain_axis=0, draw_axis=1), array_stats.ess(v, chain_axis=0, draw_axis=1, method="bulk")


def _unconstrained(model: pm.Model, post, picks: list[tuple[int, int]]) -> list[dict]:
    """Posterior draws (chain, draw) in the sampler's own coordinates."""
    free = model.free_RVs
    const = {rv: rv.type(f"{rv.name}_c") for rv in free}
    moved = [const[rv] if (t := model.rvs_to_transforms[rv]) is None else t.forward(const[rv], *rv.owner.inputs) for rv in free]
    forward = pm.compile([const[rv] for rv in free], moved, on_unused_input="ignore")
    return [
        {model.rvs_to_values[rv].name: np.asarray(v) for rv, v in zip(free, forward(*[post[rv.name].to_numpy()[c, j] for rv in free]), strict=True)}
        for c, j in picks
    ]


def pilot(model: pm.Model, seed: int):
    """Short nutpie run: the posterior, and the last draw of each chain as a starting point."""
    with model:
        idata = pm.sample(chains=4, draws=150, tune=500, target_accept=0.9, random_seed=seed, nuts_sampler="nutpie", nuts_sampler_kwargs=dict(LOW_RANK), progressbar=False)  # fmt: skip
    post = idata.posterior
    return post, [{rv.name: post[rv.name].to_numpy()[chain, -1] for rv in model.free_RVs} for chain in range(4)]


def _gram(data: dict, k: int, weight: np.ndarray) -> np.ndarray:
    """Matrix G with u' G u = weighted mean of f(x)^2 over the rows (one weight per country)."""
    b = design(data["x"])[0][k][0] @ _ROTATE
    v = weight[data["idx"]]
    return (b * v[:, None]).T @ b / v.sum()


def start_tune(data: dict, y: np.ndarray) -> dict:
    """Coordinates for the first pilot run, before anything is known about the countries."""
    nc, level = len(data["iso"]), level_weights(data, y)
    return {
        "w": np.full((nc, 2), 0.5), "knee": np.full((nc, 2), 3.0), "gram": [_gram(data, k, level[k]) for k in range(2)],
        "floor": [0.01, 0.01], "ref": [np.log(0.03)] * 2,
    }  # fmt: skip


def tuning(post, data: dict) -> dict:
    """Coordinates for the main run from pilot draws (see ``build``)."""
    flat = {n: post[n].to_numpy().reshape(-1, *post[n].shape[2:]) for k in KINDS for n in ("kappa", *(f"{v}_{k}" for v in ("u", "ln_m", "beta", "m_sd", "sigma")))}
    bases, nc = design(data["x"])[0], len(data["iso"])
    out: dict = {"w": np.zeros((nc, 2)), "knee": np.zeros((nc, 2)), "gram": [], "floor": [], "ref": []}
    for k, kind in enumerate(KINDS):
        u, ln_m, m_sd, sigma = (flat[f"{n}_{kind}"] for n in ("u", "ln_m", "m_sd", "sigma"))
        # share of each multiplier that the country's own data fix: 1 - posterior variance / variance between countries
        w = np.clip(1 - (ln_m - flat[f"beta_{kind}"] @ data["cov"].T).var(0) / (m_sd**2).mean(), 0, 1)
        weight = w * np.exp(2 * ln_m.mean(0)) / (sigma**2).mean(0)
        gram = _gram(data, k, weight if weight.sum() > 0 else np.ones(nc))
        floor = np.sqrt(np.trace(gram @ np.cov(u.T)))  # spread of the curve in the posterior: without a signal, size() is then nearly constant
        size = 0.5 * np.log((u @ gram * u).sum(1) + floor**2)
        f = u @ (bases[k][0] @ _ROTATE).T - flat["kappa"][:, None] * (u @ (bases[k][1] @ _ROTATE).T)
        info = np.zeros(nc)  # on the effect size in units of exp(phi): sum over the country's years of (f / size / sigma)^2, its mean removed
        for c in range(nc):
            g = f[:, data["idx"] == c]
            info[c] = (((g - g.mean(1, keepdims=True)) ** 2).sum(1) / np.exp(2 * (size - size.mean())) / sigma[:, c] ** 2).mean()
        out["w"][:, k] = w
        out["knee"][:, k] = np.clip(-0.5 * np.log(np.maximum(info, 1e-12)) - np.log(m_sd.mean()), -3, 8)
        out["gram"].append(gram)
        out["floor"].append(float(floor))
        out["ref"].append(float(size.mean()))
    return out


def curvature(model: pm.Model, points: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Minus the Hessian of the log posterior (finite differences of its gradient), averaged over the points; and the parameter names."""
    from pymc.blocking import DictToArrayBijection as Bij

    grad = model.compile_dlogp()
    order = [v.name for v in model.value_vars]
    total, names = 0.0, []
    for point in points:
        q = Bij.map({n: point[n] for n in order})
        n = len(q.data)
        h = np.zeros((n, n))
        for j in range(n):
            step = np.zeros(n)
            step[j] = 1e-4
            up, down = (grad(Bij.rmap(type(q)(q.data + s, q.point_map_info))) for s in (step, -step))
            h[j] = (down - up) / 2e-4
        total = total + (h + h.T) / 2
        names = [f"{n}[{j}]" for n in order for j in range(np.size(point[n]))]
    return total / len(points), names


def metric(h: np.ndarray) -> np.ndarray:
    """Covariance for the sampler: inverse curvature, with eigenvalues (after scaling) kept above a small floor."""
    d = 1 / np.sqrt(np.abs(np.diag(h)))
    e, v = np.linalg.eigh(h * d[:, None] * d[None])
    return (v / np.maximum(e, 1e-3)) @ v.T * d[:, None] * d[None]


class Redraw(BlockedStep):
    """
    After each NUTS step, per outcome, all other parameters held fixed:
    1. Redraw every country multiplier from its own conditional distribution. Given the rest, the countries are independent, so all are
       redrawn at once. The proposal is the conditional density itself, linear between 121 points over +-6 prior SD, corrected by a
       Metropolis step. A country whose one bad year can be read as a drought loss or as a shock then moves between the two readings.
    2. Change the spread between countries (m_sd) together with the multipliers of the countries that say little about themselves
       (``w`` < 0.9, fixed before the run), redrawn the same way at the new spread; the other multipliers keep their values. One accept or
       reject for all. Needed because the strong reading of one country goes with a large spread.
    Both leave the posterior unchanged.
    """

    name = "redraw"
    stats_dtypes_shapes = {"redrawn": (np.float64, []), "spread_moved": (np.float64, [])}
    _state_class = StepMethodState
    CELLS = np.linspace(-6, 6, 121)
    WIDTH = CELLS[1] - CELLS[0]

    def __init__(self, vars, data: dict, y: np.ndarray, tune_: dict, model=None, blocked: bool = True, rng=None):
        self.vars, self.y, self.t = vars, y, tune_
        self.idx, self.yidx, self.cov = data["idx"], data["yidx"], data["cov"]
        assert (np.diff(self.idx) >= 0).all()
        self.first = np.flatnonzero(np.r_[True, np.diff(self.idx) > 0])
        bases, self.dry = design(data["x"])
        self.bases = [(b @ _ROTATE, lag @ _ROTATE) for b, lag in bases]
        self.rng = np.random.default_rng(rng)

    def _natural(self, q: dict, k: int) -> dict:
        """Per outcome: mean without the multiplier part, the curve part per unit of multiplier, and the coordinates of the multiplier."""
        o, u = KINDS[k], q[f"u_{KINDS[k]}"]
        size = 0.5 * np.log(u @ self.t["gram"][k] @ u + self.t["floor"][k] ** 2) - self.t["ref"][k]
        prior = self.cov @ q[f"beta_{o}"]
        lng = q[f"long_{o}"][0] + q[f"long_{o}"][1] * self.cov[self.idx, 1]
        sigma = np.exp(q[f"ln_s_{o}"])[self.idx]
        rest = self.y[:, k] - q[f"a_{o}"][self.idx] - q[f"year_{o}"][self.yidx] - lng * (self.dry[:, 0] - q["kappa"] * self.dry[:, 1])
        unit = (self.bases[k][0] - q["kappa"] * self.bases[k][1]) @ u
        return {
            "rest": rest / sigma, "unit": unit / sigma, "prior": prior, "mid": prior + size, "size": size, "m_sd": np.exp(q[f"m_sd_{o}_log__"]),
            "w": self.t["w"][:, k], "knee": self.t["knee"][:, k],
        }  # fmt: skip

    @staticmethod
    def to_ln_m(raw: np.ndarray, p: dict) -> np.ndarray:
        v = p["mid"] + p["m_sd"] ** (1 - p["w"]) * (raw - p["w"] * p["mid"])
        return p["knee"] + np.log(np.logaddexp(0, v - p["knee"])) - p["size"]

    @staticmethod
    def to_raw(ln_m: np.ndarray, p: dict) -> np.ndarray:
        e = np.exp(ln_m + p["size"] - p["knee"])
        v = p["knee"] + e + np.log(-np.expm1(-e))
        return p["w"] * p["mid"] + (v - p["mid"]) * p["m_sd"] ** (p["w"] - 1)

    def density(self, ln_m: np.ndarray, p: dict, other: np.ndarray, nu: float, rho: float) -> np.ndarray:
        """ln conditional density of ln_m (up to a constant), for a matrix country x candidate."""
        r = p["rest"][:, None] - p["unit"][:, None] * np.exp(ln_m)[self.idx]
        z = (r**2 - 2 * rho * r * other[:, None] + other[:, None] ** 2) / (1 - rho**2)
        ll = np.add.reduceat(np.log1p(z / nu), self.first, axis=0) * (-(nu + 2) / 2)
        return ll - 0.5 * ((ln_m - p["prior"][:, None]) / p["m_sd"]) ** 2

    def _grid(self, p: dict, other: np.ndarray, nu: float, rho: float) -> np.ndarray:
        """Conditional density of each multiplier at the grid points (country x point), largest value 1."""
        lp = self.density(p["prior"][:, None] + p["m_sd"] * self.CELLS, p, other, nu, rho)
        return np.exp(np.maximum(lp - lp.max(1, keepdims=True), -600))

    def _propose(self, d: np.ndarray, p: dict) -> np.ndarray:
        """One draw of ln_m per country from the density that is linear between the grid points."""
        n = len(d)
        cum = np.cumsum((d[:, :-1] + d[:, 1:]) / 2, axis=1)
        j = np.minimum((cum < self.rng.uniform(size=n)[:, None] * cum[:, -1:]).sum(1), cum.shape[1] - 1)
        lo, hi, v = d[np.arange(n), j], d[np.arange(n), j + 1], self.rng.uniform(size=n)
        share = v * (lo + hi) / (lo + np.sqrt(lo**2 + v * (hi**2 - lo**2)))  # inverse of the distribution function inside the cell
        return p["prior"] + p["m_sd"] * (self.CELLS[j] + self.WIDTH * share)

    def _ln_q(self, ln_m: np.ndarray, d: np.ndarray, p: dict) -> np.ndarray:
        """ln density of that proposal at ln_m; minus infinity outside the grid."""
        at = ((ln_m - p["prior"]) / p["m_sd"] - self.CELLS[0]) / self.WIDTH
        j, c = np.clip(np.floor(at).astype(int), 0, d.shape[1] - 2), np.arange(len(d))
        value = d[c, j] + (at - j) * (d[c, j + 1] - d[c, j])
        inside = (at >= 0) & (at <= d.shape[1] - 1)
        total = ((d[:, :-1] + d[:, 1:]) / 2).sum(1) * self.WIDTH * p["m_sd"]
        return np.where(inside, np.log(np.where(inside, value, 1.0)) - np.log(total), -np.inf)

    def _countries(self, ln_m: np.ndarray, p: dict, d: np.ndarray, other: np.ndarray, nu: float, rho: float) -> tuple[np.ndarray, np.ndarray]:
        """Move 1."""
        new = self._propose(d, p)
        e = self.density(np.column_stack([ln_m, new]), p, other, nu, rho)
        back = self._ln_q(ln_m, d, p)  # minus infinity: the proposal could not return, so stay
        go = np.log(self.rng.uniform(size=len(new))) < e[:, 1] - e[:, 0] + back - self._ln_q(new, d, p)
        return np.where(go, new, ln_m), go

    def _spread(self, ln_m: np.ndarray, p: dict, d: np.ndarray, other: np.ndarray, nu: float, rho: float) -> tuple[np.ndarray, dict, bool]:
        """Move 2: a random walk in ln m_sd; the prior of m_sd is the one in ``build``."""
        free = p["w"] < 0.9
        p2 = p | {"m_sd": p["m_sd"] * np.exp(self.rng.choice([0.1, 0.5]) * self.rng.normal())}
        d2 = self._grid(p2, other, nu, rho)
        new = np.where(free, self._propose(d2, p2), ln_m)
        ratio = 0.0
        for sign, v, pp, dd in ((1, new, p2, d2), (-1, ln_m, p, d)):
            target = self.density(v[:, None], pp, other, nu, rho)[:, 0].sum() - len(v) * np.log(pp["m_sd"])
            target -= 0.5 * ((np.log(pp["m_sd"]) - np.log(0.7)) / 0.6) ** 2
            ratio += sign * (target - self._ln_q(v, dd, pp)[free].sum())
        if np.isfinite(ratio) and np.log(self.rng.uniform()) < ratio:
            return new, p2, True
        return ln_m, p, False

    def step(self, point):
        q = dict(point)
        nu, rho = 1 + np.exp(q["nu_1_log__"]), -0.95 + 1.9 / (1 + np.exp(-q["rho_interval__"]))
        parts, taken, moved = [self._natural(q, k) for k in (0, 1)], [], []
        ln_m = [self.to_ln_m(q[f"m_raw_{o}"], p) for o, p in zip(KINDS, parts, strict=True)]
        for k, kind in enumerate(KINDS):
            p = parts[k]
            other = parts[1 - k]["rest"] - parts[1 - k]["unit"] * np.exp(ln_m[1 - k])[self.idx]
            d = self._grid(p, other, nu, rho)
            ln_m[k], go = self._countries(ln_m[k], p, d, other, nu, rho)
            ln_m[k], p, jumped = self._spread(ln_m[k], p, d, other, nu, rho)
            if jumped:  # the coordinates of every country depend on m_sd
                q[f"m_sd_{kind}_log__"] = np.asarray(np.log(p["m_sd"]))
                q[f"m_raw_{kind}"] = self.to_raw(ln_m[k], p)
            else:
                q[f"m_raw_{kind}"] = np.where(go, self.to_raw(ln_m[k], p), q[f"m_raw_{kind}"])
            parts[k] = p
            taken.append(go.mean())
            moved.append(jumped)
        return q, [{"redrawn": float(np.mean(taken)), "spread_moved": float(np.mean(moved))}]


def sample(data: dict, y: np.ndarray | None = None, keep: int = 1000, seed: int = 1, **kw) -> dict:
    """
    Posterior draws (``keep`` of them) as arrays, with the worst r-hat over the shared parameters and the divergence count. A first pilot
    run sets the sampler's coordinates (``tuning``); a second gives the starting points and the metric: the curvature of the
    log posterior, averaged over 12 of its draws. Each chain starts where its own pilot chain ended; from one common default start, chains
    got stuck in different solutions for single countries (r-hat up to 3.1).
    """
    import arviz as az

    opts = {**SAMPLE, **kw}
    tune = tuning(pilot(build(data, y), seed)[0], data)
    model = build(data, y, tune)
    post, starts = pilot(model, seed + 500)
    cov = metric(curvature(model, _unconstrained(model, post, [(j % 4, 149 - 12 * (j // 4)) for j in range(12)]))[0])
    with model:
        step = pm.NUTS(scaling=cov, is_cov=True, target_accept=opts.pop("target_accept"))
        hop = Redraw([model.rvs_to_values[model[f"{v}_{k}"]] for k in KINDS for v in ("m_raw", "m_sd")], data, data["y"] if y is None else y, tune)
        idata = pm.sample(**opts, cores=4, step=[step, hop], initvals=starts[: opts["chains"]], random_seed=seed, progressbar=False)
    post = idata.posterior
    n = opts["chains"] * opts["draws"]
    pick = np.linspace(0, n - 1, min(keep, n)).astype(int)
    out = {v: post[v].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()[pick] for v in NAMES}
    s = az.summary(idata, var_names=KEY, round_to="none")
    out["rhat"], out["worst"] = np.array(float(s["r_hat"].max())), np.array(str(s["r_hat"].astype(float).idxmax()))
    out["ess"] = np.array(float(s["ess_bulk"].min()))
    full = az.summary(idata, round_to="none")  # every parameter, country and year effects included
    r_all = full["r_hat"].astype(float)
    out["rhat_all"], out["worst_all"] = np.array(float(r_all.max())), np.array(str(r_all.idxmax()))
    out["n_above"], out["ess_all"] = np.array(int((r_all > 1.01).sum())), np.array(float(full["ess_bulk"].astype(float).min()))
    out["m_sd_rhat"] = np.array([float(s.loc[f"m_sd_{k}", "r_hat"]) for k in KINDS])
    out["centred"], out["knee"] = tune["w"], tune["knee"]
    out["divergences"] = np.array(int(idata.sample_stats["diverging"].sum()))
    out["redrawn"] = np.array(float(idata.sample_stats["redrawn"].mean()))
    out["spread_moved"] = np.array(float(idata.sample_stats["spread_moved"].mean()))
    out["steps"] = idata.sample_stats["n_steps"].mean("draw").to_numpy().round()
    out["div_chain"] = idata.sample_stats["diverging"].sum("draw").to_numpy()
    return out


def effects(p: dict, x: np.ndarray, idx: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drought part g (draws, rows, outcome) this year, and the mean of it over the previous five years."""
    bases, dry = design(x)
    now, lag = [], []
    for k, kind in enumerate(KINDS):
        lng = p[f"long_{kind}"][:, :1] + p[f"long_{kind}"][:, 1:] * cov[idx, 1][None]
        for out, b, d in ((now, bases[k][0], dry[:, 0]), (lag, bases[k][1], dry[:, 1])):
            out.append(p[f"mult_{kind}"][:, idx] * (p[f"coef_{kind}"] @ b.T) + lng * d[None])
    return np.stack(now, -1), np.stack(lag, -1)


def loglik(p: dict, data: dict, y: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise log density of (area, yield) jointly and of production alone; draws x rows."""
    y = data["y"] if y is None else y
    now, lag = effects(p, data["x"], data["idx"], data["cov"])
    s = np.stack([p[f"sigma_{k}"][:, data["idx"]] for k in KINDS], -1)
    mu = np.stack([p[f"a_{k}"][:, data["idx"]] + p[f"year_{k}"][:, data["yidx"]] for k in KINDS], -1)
    e = y[None] - mu - now + p["kappa"][:, None, None] * lag
    nu, rho = p["nu"][:, None], p["rho"][:, None]
    r = e / s
    q = (r[..., 0] ** 2 - 2 * rho * r[..., 0] * r[..., 1] + r[..., 1] ** 2) / (1 - rho**2)
    joint = (
        gammaln((nu + 2) / 2) - gammaln(nu / 2) - np.log(nu * np.pi) - 0.5 * np.log(1 - rho**2)
        - np.log(s).sum(-1) - (nu + 2) / 2 * np.log1p(q / nu)
    )  # fmt: skip
    sp = np.sqrt(s[..., 0] ** 2 + s[..., 1] ** 2 + 2 * rho * s[..., 0] * s[..., 1])
    z = e.sum(-1) / sp
    prod = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - np.log(sp) - (nu + 1) / 2 * np.log1p(z**2 / nu)
    return joint, prod
