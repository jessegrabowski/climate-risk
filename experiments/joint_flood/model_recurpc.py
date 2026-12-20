"""19 Dec 2026, approved by Jan ("Yes, per country"): model_recurmf with one spread of district recurring shares per country instead of one for all.

Why: in the last probe of model_recurmf the shared spread sat at 1.15-1.18 while the districts of Thailand and Viet Nam, which pin it, spread by 1.05; it had about
10 effective draws in 480. One number did not seem to fit all countries.

Model change, and the only one: rec_sd[c] = exp(m + w x e_c), with m ~ Normal(log 0.4, 0.7) (log of the typical country's spread) and w ~ HalfNormal(0.5) (how far
countries differ). Countries with little information are pulled towards the typical spread; no on/off rule. The priors were set from prior draws alone
(prior_spread.py), to cover roughly what HalfNormal(0.5) allowed and the 1.05 seen.

Coordinates only, no change of model:
- The country's median share is sampled (log mean level - rec_sd^2 / 2); HalfNormal(0.01) stays on the mean level, with the Jacobian. The draws of rec_level are
  still the mean level.
- Centred countries (model_final.mixed_centred: Thailand, Viet Nam in set 29) have their spread sampled directly, the others through standard normals.
Everything else as model_recurmf, which is unchanged. Check: check_countryspread.py.
"""
import model_final
import model_recur  # noqa: F401  (sets WT_CAP, LOW_BAND, RECUR, REC_FAST)
from model_final import *  # noqa: F403

model_final.REC_CENTRED = "mixedfull"
model_final.REC_EXACT = "op"
model_final.REC_SPREAD = "country"
LOW_BAND = True
build = model_final.build
SAVE_POST = True
