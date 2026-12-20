"""Starting values of the recurring-water terms, from the satellite looks alone (19 Dec 2026, coordinator). They change where the chains start, never the model.

Rule, the same for every set, every country and the real records; no simulated truth and no earlier fit is used:
- Recurring water is there in nearly every look, event water in few. So a district's recurring share is read from its DRIEST QUARTER of looks (smallest flooded shares,
  at least one look): share = (flooded pixel-views + 1) / (pixel-views): the mean share given the count under a flat prior, which the model's
  own prior nearly is at these sizes. Without recurring water the start is then about one pixel-view over everything seen in those looks.
- Country level (rec_level): the same ratio with all the country's driest-quarter looks pooled. Countries without looks (Timor-Leste) keep the model's default start.
- District shares (log_rec_d, centred countries only): the district's own ratio.
- Spread of districts (rec_sd): standard deviation of the log district shares around their country, over the centred countries; default start if there are none.
Jitter, separate per chain and per value: normal on the log scale, with standard deviation the largest of 0.5, the counting error sqrt(trigamma(flooded + 1)) (1.28 where
all those looks are empty), and the distance to the same ratio from the driest HALF of the looks (how much the answer depends on the choice of a quarter), the last
counted up to 1.5: that half takes in event water too, and wider starts reach values the looks rule out (1e-13 or 0.05 in countries without recurring water). rec_sd: 0.5. All other parameters keep PyMC's start
and its uniform(-1, 1) jitter. The four starting sets are numbered 0-3 in the order the sampler asks for them, so they can be written down before a run.
"""

import dataclasses
import threading

import numpy as np
from scipy.special import polygamma


def dry_share(g, d, part):
    """Flooded and seen pixel-views in each district's driest `part` of looks."""
    K, N, e = np.asarray(d["K_ev"], float), g["ev_n"].astype(float), g["ev_d"]
    n = len(g["c"])
    o = np.lexsort((K / N, e))
    cnt = np.bincount(e, minlength=n)
    rank = np.arange(len(e)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    keep = o[rank < np.maximum(1, np.floor(part * cnt))[e[o]]]
    return np.bincount(e[keep], K[keep], n), np.bincount(e[keep], N[keep], n)


def estimates(g, d, cen, seen):
    """Log starting values and their jitter SD: country levels (nan without looks), centred districts, spread. cen: centred flag per seen district."""
    (k1, n1), (k2, n2) = dry_share(g, d, 0.25), dry_share(g, d, 0.5)
    c, C = g["c"], g["C"]
    lg = lambda k, n: np.log((k + 1) / n)  # noqa: E731
    sd = lambda k1, n1, k2, n2: np.maximum.reduce([np.full(len(k1), 0.5), np.sqrt(polygamma(1, k1 + 1)), np.minimum(np.abs(lg(k1, n1) - lg(k2, n2)), 1.5)])  # noqa: E731
    by = [np.bincount(c, x, C) for x in (k1, n1, k2, n2)]
    has = by[1] > 0
    lev, lsd = np.full(C, np.nan), np.full(C, np.nan)
    lev[has], lsd[has] = lg(by[0][has], by[1][has]), sd(*(x[has] for x in by))
    i = seen[cen]
    dis, dsd = lg(k1[i], n1[i]), sd(k1[i], n1[i], k2[i], n2[i])
    spread = float(np.sqrt(np.mean([np.var(dis[c[i] == k]) for k in np.unique(c[i])]))) if len(i) else None
    return dict(level=lev, level_sd=lsd, district=dis, district_sd=dsd, spread=spread, spread_by={int(k): float(dis[c[i] == k].std()) for k in np.unique(c[i])})


def start_sets(est, seed, chains):
    """The jittered starting values of each chain (log scale)."""
    out = []
    for j in range(chains):
        r = np.random.default_rng([seed, 19122026, j])
        out.append(dict(level=est["level"] + est["level_sd"] * r.normal(size=len(est["level"])), district=est["district"] + est["district_sd"] * r.normal(size=len(est["district"])),
                        spread=None if est["spread"] is None else float(np.log(est["spread"]) + 0.5 * r.normal())))
    return out


def country_start(z, est, seen, cen, c):
    """model_recurpc.py: the same data-based values in that model's coordinates. Spread of a centred country: its own districts' SD (counted from the same driest quarter),
    with the chain's spread jitter; typical spread: their mean log. Median level: the chain's mean level minus spread^2 / 2, with the prior's typical spread (0.4) where a
    country is not centred. Between-country SD and the standard normals keep the default start."""
    import model_final as mfin

    out = dict(rec_logmed=z["level"] - 0.5 * np.exp(mfin.REC_SPREAD_PRIOR[0]) ** 2)
    if est["spread_by"]:
        k = np.array(sorted(est["spread_by"]))
        lt = np.log([est["spread_by"][j] for j in k]) + (z["spread"] - np.log(est["spread"]))
        out["rec_logmed"][k] = z["level"][k] - 0.5 * np.exp(lt) ** 2
        out |= dict(log_rec_sd_c=lt, rec_sd_mid=np.array([lt.mean()]), log_rec_d=z["district"])
    return out


def offsets(m):
    """Place of each free variable in the sampler's flat vector (nutpie: free_RVs in order)."""
    p, off, at = m.initial_point(), {}, 0
    for v in m.free_RVs:
        nm = m.rvs_to_values[v].name
        n = int(np.asarray(p[nm]).size)
        off[nm], at = (at, at + n), at + n
    return off


def with_starts(compiled, m, g, d, cen, seen, seed=1, chains=4):
    """The compiled model with the recurring terms' starting values replaced. Returns (compiled, estimates, starting sets)."""
    off = offsets(m)
    assert max(b for _, b in off.values()) == compiled.n_dim
    est = estimates(g, d, cen, seen)
    sets, base, lock, calls = start_sets(est, seed, 4 * chains), compiled.initial_point_func, threading.Lock(), [0]

    def start(s=None):
        x = np.array(base(s))
        with lock:
            j = calls[0]
            calls[0] += 1
        z = sets[j % len(sets)]
        ok = np.isfinite(z["level"])
        if "rec_logmed" in off:  # 19 Dec, model_recurpc.py: one spread per country, median level sampled (country_start)
            for nm, v in country_start(z, est, seen, cen, g["c"]).items():
                a, b = off[nm]
                w = np.isfinite(v)
                x[a:b][w] = v[w]
            print(f"start {j} given to a chain: country medians, {len(est['spread_by'])} country spreads, {len(z['district'])} districts", flush=True)
            return x
        a, b = off["rec_level_log__"]
        x[a:b][ok] = z["level"][ok]
        if "log_rec_d" in off and len(z["district"]):
            a, b = off["log_rec_d"]
            assert b - a == len(z["district"])
            x[a:b] = z["district"]
            a, b = off["rec_sd_log__"]
            x[a:b] = z["spread"]
        print(f"start {j} given to a chain: log density terms replaced for {int(ok.sum())} countries, {len(z['district'])} districts", flush=True)
        return x

    return dataclasses.replace(compiled, initial_point_func=start), est, sets
