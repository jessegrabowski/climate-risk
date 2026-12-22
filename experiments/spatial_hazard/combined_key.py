"""
Combined district key (task 21 Dec e): share_i proportional to area x density^a x (map/area)^b, map = where floods are reported (past_floods_key.py).

a = 1, b = 0 is the population key; a = 0, b = 1 the map alone. Written per km2, so shares do not depend on how finely a country is cut into districts.
Two parts, one posterior. A flood sits at one district of its named area:
    where:  q_i = area x density^a1 x (map/area)^b1     from placed floods the map has not seen (log share of q inside the named area)
    cost:   c_i = density^d x (map/area)^l               from priced floods: ln damage = country + year trend + country-year effect + nu ln(districts named)
                                                         + ln(mean of c over the named area, weighted by q) + normal error
Loss key: q x c, so a = a1 + d and b = b1 + l. Cost priors sit halfway between the two special cases. The map's uncertainty is carried by refitting over many map draws.
"""

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.sparse as ps
import pytensor.tensor as pt
import scipy.sparse as sp

PRIOR = dict(a1=(0.0, 0.5), b1=(1.0, 0.5), d=(0.5, 0.75), l=(-0.5, 0.75))
CITIES = ["Hà Nội", "Hồ Chí Minh", "Bangkok Metropolis", "Metropolitan Manila", "Jakarta Raya"]


def member(unions, n):
    """Floods x districts matrix of ones."""
    rows = np.repeat(np.arange(len(unions)), [len(u) for u in unions])
    return sp.csr_matrix((np.ones(len(rows)), (rows, np.concatenate(unions))), shape=(len(unions), n))


def build(iso, area, pop, counts, priced, f0, prior=None):
    """counts: named areas of floods the map has not seen; priced: DataFrame with u, c, y, usd. f0: one map draw (log pattern per district)."""
    prior = {**PRIOR, **(prior or {})}
    n = len(iso)
    x = np.log(np.maximum(pop, 1.0) / area)
    x = x - np.average(x, weights=pop)
    names = sorted(set(iso))
    seen = [names.index(iso[u[0]]) for u in counts]
    group, _ = pd.factorize(priced.c + priced.y.astype(str))
    country = np.array([names.index(c) for c in priced.c])
    size = np.log([len(u) for u in priced.u])
    ld = np.log(priced.usd.to_numpy(float))
    year = (priced.y.to_numpy(float) - 2011.5) / 10

    def add(m, w):
        return pt.log(ps.structured_dot(pytensor.sparse.as_sparse_variable(m), w[:, None])[:, 0])

    with pm.Model() as model:
        f = pm.Data("f", f0)
        a1, b1, d, l_ = (pm.Normal(k, *prior[k]) for k in ("a1", "b1", "d", "l"))
        rate = x + f
        q = pt.exp(np.log(area) - np.log(area).mean() + a1 * x + b1 * rate)
        if len(counts):
            inside = add(member(counts, n), q)
            total = add(member([np.flatnonzero(iso == c) for c in names], n), q)
            pm.Potential("where", (inside - total[np.array(seen)]).sum())
        m = member(list(priced.u), n)
        cost = add(m, q * pt.exp(d * x + l_ * rate)) - add(m, q)
        base = pm.Normal("base", 3.0, 3.0)
        by_country = pm.HalfNormal("sd_country", 1.5) * pm.Normal("z_country", 0, 1, shape=len(names))
        by_group = pm.HalfNormal("sd_group", 1.0) * pm.Normal("z_group", 0, 1, shape=int(group.max()) + 1)
        mu = (
            base
            + by_country[country]
            + by_group[group]
            + pm.Normal("trend", 0, 1) * year
            + pm.Normal("nu", 0.5, 0.5) * (size - size.mean())
            + cost
        )
        pm.Normal("ln_damage", mu, pm.HalfNormal("sd", 3.0), observed=ld)
    return model


def fit(iso, area, pop, counts, priced, maps, *, seed=1, chains=2, tune=400, draws=200, cores=2, prior=None):
    """One short fit per map draw; returns all draws with the index of their map draw, and the worst r-hat within a map draw."""
    import arviz as az
    import nutpie

    names = ["a1", "b1", "d", "l", "nu", "sd", "sd_group", "trend"]
    compiled = nutpie.compile_pymc_model(build(iso, area, pop, counts, priced, maps[0], prior), backend="numba")
    out, worst, div = [], [], 0
    for k, f in enumerate(maps):
        t = nutpie.sample(
            compiled.with_data(f=np.asarray(f, float)),
            chains=chains,
            cores=cores,
            tune=tune,
            draws=draws,
            seed=seed * 1000 + k,
            target_accept=0.9,
            progress_bar=False,
        )
        post = t.posterior.to_dataset() if hasattr(t.posterior, "to_dataset") else t.posterior
        div += int(t.sample_stats["diverging"].sum())
        if chains > 1:
            worst.append(max(float(az.rhat(post[v].to_numpy())) for v in ("a1", "b1", "d", "l")))
        out.append(
            pd.DataFrame({v: post[v].to_numpy().ravel() for v in names}).assign(
                map=k, chain=np.repeat(np.arange(chains), draws)
            )
        )
    o = pd.concat(out, ignore_index=True)
    o["a"], o["b"] = o.a1 + o.d, o.b1 + o.l
    return o, (float(np.max(worst)) if worst else np.nan), div


def shares(iso, area, pop, a, b, f):
    """District shares within each country, one row per draw of (a, b, f)."""
    x = np.log(np.maximum(pop, 1.0) / area)
    w = np.log(area) + np.asarray(a)[:, None] * x + np.asarray(b)[:, None] * (x + np.asarray(f))
    w[:, pop <= 0] = -np.inf
    s = np.empty_like(w)
    for c in np.unique(iso):
        i = iso == c
        z = np.exp(w[:, i] - w[:, i].max(1, keepdims=True))
        s[:, i] = z / z.sum(1, keepdims=True)
    return s
