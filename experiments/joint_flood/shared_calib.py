"""Shared satellite error, calibrated (14 Dec 2026, after set 26). The measurement in model_wide.shared_error reads 10-25% low when event sizes are as uneven as in the real
footprints: few big events, districts with few looks, and flooded shares that cannot exceed 1. Here the same measurement is repeated on events drawn with KNOWN size and reach on the real
footprints, and the assumed values are adjusted until the repeated measurement gives on average what was measured (indirect inference). No flood rate, covariate or true value is used.
The scatter of the repeated measurement gives the uncertainty of the size, which the model carries as one parameter (model_final.py)."""
import numpy as np

from scipy.optimize import nnls
from scipy.stats import gamma, norm

KM_EDGES = np.array([0, 25, 50, 100, 200, 300, 500, 800, 1500.0])
KM_REACH = np.array([25, 50, 100, 200, 400, 800.0])
MID = (KM_EDGES[1:] + KM_EDGES[:-1]) / 2
BELL = np.exp(-0.5 * (MID[:, None] / KM_REACH) ** 2)
NW = 100  # random waves per reach


def km_apart(lon, lat, a, b):
    return 111.2 * np.hypot((lon[a] - lon[b]) * np.cos(np.deg2rad((lat[a] + lat[b]) / 2)), lat[a] - lat[b])


class Looks:
    """Geometry of the repeated looks, prepared once."""

    def __init__(self, g):
        self.e_d, self.N, self.E, self.n = g["ev_d"], g["ev_n"].astype(float), g["ev_e"], len(g["c"])
        self.nl = np.bincount(self.e_d, minlength=self.n)
        self.Nt = np.bincount(self.e_d, self.N, self.n)
        self.groups = [np.flatnonzero(self.E == e) for e in np.unique(self.E)]
        self.pairs, self.km = [], []
        for j in self.groups:
            a, b = np.triu_indices(len(j), 1)
            h = np.digitize(km_apart(g["lon"][self.e_d[j]], g["lat"][self.e_d[j]], a, b), KM_EDGES) - 1
            k = h < len(MID)
            self.pairs.append((a[k].astype("i4"), b[k].astype("i4"), h[k].astype("i1")))
            lo, la = g["lon"][self.e_d[j]], g["lat"][self.e_d[j]]
            self.km.append(111.2 * np.column_stack([lo * np.cos(np.deg2rad(la.mean())), la]))

    def measure(self, K):
        """Shared part by distance and spread of single looks (same formulas as model_wide.shared_error)."""
        nl, e_d, N = self.nl, self.e_d, self.N
        Kt = np.bincount(e_d, K, self.n)
        ok = (Kt[e_d] >= 20) & (nl[e_d] >= 3)
        mu = N * (Kt / np.maximum(self.Nt, 1))[e_d]
        z = np.where(ok, K / np.maximum(mu, 1e-12), 0.0)
        num, den = np.zeros(len(MID)), np.zeros(len(MID))
        for j, (a, b, h) in zip(self.groups, self.pairs, strict=True):
            k = ok[j][a] & ok[j][b]
            zz, looks = (z[j][a] * z[j][b])[k], np.sqrt(nl[e_d[j]][a] * nl[e_d[j]][b])[k]
            num += np.bincount(h[k], zz, len(MID))
            den += np.bincount(h[k], (looks - zz) / (looks - 1), len(MID))
        big = ok & (mu >= 20)
        z2 = z[big] ** 2 - 1 / mu[big]
        return num / np.maximum(den, 1) - 1, float(z2.sum() / ((nl[e_d[big]] - z2) / (nl[e_d[big]] - 1)).sum() - 1)

    def draw(self, rng, share, amp, single):
        """Flooded counts with gamma event sizes of variance ``single`` whose shared covariance is BELL @ amp."""
        part = normal_parts(amp, single)
        x = np.sqrt(max(1 - part.sum(), 0)) * rng.normal(size=len(self.e_d))
        for j, km in zip(self.groups, self.km, strict=True):
            for a, reach in zip(part, KM_REACH, strict=True):
                if a > 1e-6:
                    x[j] += np.sqrt(a * 2 / NW) * np.cos(km @ (rng.normal(size=(2, NW)) / reach) + rng.uniform(0, 2 * np.pi, NW)).sum(1)
        size = gamma.ppf(norm.cdf(x).clip(1e-12, 1 - 1e-12), 1 / single, scale=single)
        return np.minimum(rng.poisson(self.N * share[self.e_d] * size), self.N.astype(int)).astype(float)


def trim(amp, limit):
    """Keep the size at distance 0 below ``limit`` by taking away from the shortest reaches first: the value at distance 0 is an extrapolation of those, the rest was measured."""
    amp = np.array(amp, float)
    for k in range(len(amp)):
        amp[k] -= min(amp[k], max(amp.sum() - limit, 0.0))
    return amp


def normal_parts(amp, single):
    """Variance shares of the smooth normal fields that give gamma sizes the covariance BELL @ amp (Hermite series of the normal-to-gamma map, inverted on a grid)."""
    x, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    f = gamma.ppf(norm.cdf(x).clip(1e-12, 1 - 1e-12), 1 / single, scale=single)
    h0, h1, coef, fact = np.ones_like(x), x, [], 1.0
    for k in range(1, 13):
        fact *= k
        coef.append((w * f * h1).sum() ** 2 / fact)
        h0, h1 = h1, x * h1 - k * h0
    r = np.linspace(0, 1, 401)
    cov = (np.array(coef)[:, None] * r ** np.arange(1, 13)[:, None]).sum(0) * single / sum(coef)
    part = nnls(BELL, np.interp(BELL @ amp, cov, r))[0]
    return part / max(part.sum() / 0.99, 1.0)


def calibrate(g, K, rounds=4, reps=12, seed=11):
    """amp (weights of the bell curves), single, SD of the log size, and a summary. ``share``: lightly smoothed own average of each district, needed only for counting noise and the cap at 1."""
    lk = Looks(g)
    K = np.asarray(K, float)
    by_km, single_m = lk.measure(K)
    Kt = np.bincount(lk.e_d, K, lk.n)
    share = (Kt + 2 * Kt.sum() / lk.Nt.sum() * lk.Nt / np.maximum(lk.nl, 1)) / np.maximum(lk.Nt + 2 * lk.Nt / np.maximum(lk.nl, 1), 1)
    fit = lambda v: nnls(BELL, np.maximum(v, 0))[0]  # noqa: E731
    target = fit(by_km)
    info = dict(measured_by_km=by_km.round(2).tolist(), measured_single=round(single_m, 2))
    if target.sum() < 0.05:  # looks of one event are independent: nothing to calibrate
        return target, single_m, 0.05, info
    curve, single = BELL @ target, single_m
    for r in range(rounds):
        rng = np.random.default_rng(seed)  # same random numbers every round, so rounds differ only by the assumed values
        amp = fit(curve)
        amp = trim(amp, 0.95 * single)
        sims = [lk.measure(lk.draw(rng, share, amp, single)) for _ in range(reps if r < rounds - 1 else 2 * reps)]
        got = np.mean([s[0] for s in sims], 0)
        one = np.mean([s[1] for s in sims])
        if r < rounds - 1:
            curve = np.maximum(curve * np.clip((BELL @ target) / np.maximum(got, 0.02), 0.6, 1.6), 0)
            single = single * float(np.clip(single_m / one, 0.6, 1.6))
    size = np.array([fit(s[0]).sum() for s in sims])
    info |= dict(redrawn_by_km=got.round(2).tolist(), redrawn_single=round(float(one), 2), used_by_km=(BELL @ amp).round(2).tolist())
    return amp, float(single), float(np.clip(np.std(np.log(np.maximum(size, 0.02))), 0.05, 0.6)), info
