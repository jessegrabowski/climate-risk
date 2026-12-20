"""Prior draws of the district spread of recurring shares: one shared half-normal (model_recurmf) against one per country with a common distribution (model_recurpc)."""
import model_final as mf
import numpy as np

r, n = np.random.default_rng(19), 400_000
old = np.abs(r.normal(0, 0.5, n))
m0, ms, ws = mf.REC_SPREAD_PRIOR
m, w = r.normal(m0, ms, n), np.abs(r.normal(0, ws, n))
a, b = np.exp(m + w * r.normal(size=n)), np.exp(m + w * r.normal(size=n))
for nm, x in (("shared, HalfNormal(0.5)", old), ("per country", a)):
    print(f"{nm:24s} 5/25/50/75/95%", np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95]).round(2), f"P(>1.05) {np.mean(x > 1.05):.3f}  P(>2) {np.mean(x > 2):.3f}  P(>3) {np.mean(x > 3):.4f}")
ratio = np.exp(np.abs(np.log(a / b)))
print("ratio of two countries' spreads, 50/90%", np.quantile(ratio, [0.5, 0.9]).round(2))
lev = np.abs(r.normal(0, mf.REC_SD, n))
for nm, x in (("shared", old), ("per country", a)):
    print(f"{nm}: district share 50/95/99%", np.quantile(lev * np.exp(x * r.normal(size=n) - x**2 / 2), [0.5, 0.95, 0.99]).round(4))
