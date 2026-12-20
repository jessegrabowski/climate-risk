"""Option B, approved by Jan on 17 Dec 2026 ("Yes, both"): model_lowband (fix c) plus a recurring-water term, separate from event floods.

Why: in simulated set 29 (set 28 plus recurring pixels in Thailand and Viet Nam at the real shares) the current form took recurring water for flood rate:
country means 17-33 times too high, district coverage 0.52. Cutting the data instead would remove 59-97% of the flooded looks, and in monsoon floodplains
land that is wet most years is largely the hazard itself, so it is modelled, not removed.

Form: each seen district d has a recurring wet share per look, r_db = rec_level[c] x exp(rec_sd x e_d - rec_sd^2 / 2) x (exp(rec_low[c]) in HAND bins 0-1, else 1),
summed over its height bins with the pixel-view weights: rec_share_d. A look of event e then has mean n_de x (share_d x exp(err_d) + rec_share_d):
the event part is scaled by the look's event size (gamma, shape kappa), the recurring part is not. What tells them apart: the event part varies from event to event
(variance mu_ev^2 / kappa), the recurring part does not, and only the event part follows the terrain curve. The event flood rate keeps its current form exactly.
Shrinkage: rec_level ~ HalfNormal(0.01) per country (mode 0; real total flooded share per look is about 0.009), so countries without recurring water keep about 0.
Why per district and not per district and band: two bands per district would double the district terms (about 2,000 more) with little data each on the band split;
the split (rec_low) is set per country, where the bin counts of many districts inform it. The lowest band is HAND bins 0-1, as in pixel_recur.py and simulate.py.
Downstream (Jan, 17 Dec): rec_share is its own layer beside the event-flood chance p = 1 - exp(-lambda q); not merged.
Likelihood: the event + recurring sum is replaced by the negative binomial with the same mean and variance (negbin_rec_sum); with rec_share = 0 it is the old one.
Guide (sampler path only): the recurring share is taken out of the observed share before a rate is read from it.
"""
import model_final
from model_final import *  # noqa: F403

model_final.WT_CAP = 0.85
model_final.LOW_BAND = True
model_final.RECUR = True
model_final.REC_FAST = True  # 17 Dec: same density, gamma functions only where K > 0 (identity check: logp equal to 1e-6 in 1.3e8, gradients to 4e-6, at 5 points; gradient 0.058 s against 0.154 s)
LOW_BAND = True
build = model_final.build

SAVE_POST = True  # storage only: 100 draws of every free parameter plus s, level, kappa, log_lam (read by simulate.py)
