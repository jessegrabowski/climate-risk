"""Prior draws of model_recurtot: the median level, the mean level it implies, district shares; beside model_recurpc's prior on the mean."""
import model_final as mf
import numpy as np

r, n = np.random.default_rng(20), 2_000_000
m0, ms, ws = mf.REC_SPREAD_PRIOR
s = np.exp(r.normal(m0, ms, n) + np.abs(r.normal(0, ws, n)) * r.normal(size=n))
lev, e = np.abs(r.normal(0, mf.REC_SD, n)), r.normal(size=n)
Q = [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
show = lambda nm, x: print(f"{nm:34s}", " ".join(f"{q:.2g}" for q in np.quantile(x, Q)), f"| P(>0.05) {np.mean(x > 0.05):.3f} P(>0.25) {np.mean(x > 0.25):.4f} P(>1) {np.mean(x > 1):.4f}")  # noqa: E731
print("quantiles", Q)
show("spread", s)
show("NEW  median level", lev)
show("NEW  implied mean level", lev * np.exp(s**2 / 2))
show("NEW  district share", lev * np.exp(s * e))
show("OLD  mean level", lev)
show("OLD  implied median level", lev * np.exp(-(s**2) / 2))
show("OLD  district share", lev * np.exp(s * e - s**2 / 2))
for a, b in ((0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 99)):
    k = (s > a) & (s <= b)
    print(f"spread {a}-{b}: {k.mean():.3f} of draws, median of new mean level {np.median((lev * np.exp(s**2 / 2))[k]):.3g}")
