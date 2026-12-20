"""Fix (c), approved by Jan on 16 Dec 2026 ("Yes, approve both"): model_cap85 with each country's level (and every district's log rate) measured at the
lowest occupied HAND bin of its unit, instead of at HAND = 0.

Change: q = exp(-(Lb[b] - Lb[lowest]) @ s), so the rate parameter is the rate in the lowest band, and the lowest-segment slope s[u, 0] only sets how fast the rate falls
above it. In the old form, a steep s[u, 0] (real Thailand and Viet Nam, about 10-13) also lowered the lowest band (q = exp(-0.043 x s0) in Thailand) and the country
level had to rise with it: a level-against-slope ridge (r-hat 1.54 in the real fit). Here the two no longer trade off.
This is a reparameterisation of the rate, plus one small prior shift: the priors on level, field and district noise now act on the log rate at the lowest band.
The two differ by Lb[lowest] @ s, which is 0 where bin 0 is occupied (Laos, Philippines, Indonesia unit 0). Elsewhere it is about 0.03 at the prior's slopes and about
0.4-0.5 at Thailand's real slope, small against the level prior's sd of 3. Simulated truths are compared on the same scale (simulate.py converts them with
model_final.low_band_shift). Flood chance downstream stays p = 1 - exp(-lambda q), with this q. Everything else is model_cap85 unchanged.
"""
import model_final
from model_final import *  # noqa: F403

model_final.WT_CAP = 0.85
model_final.LOW_BAND = True
LOW_BAND = True
build = model_final.build

SAVE_POST = True  # storage only: 100 draws of every free parameter plus s, level, kappa, log_lam, for the level-against-slope check (read by simulate.py)
