"""model_final.py without look weights: every satellite look counts once (wt = 1).

Reason (15 Dec 2026): the weight wt = (1/mu + single) / (1/mu + single - shared) assumes the error field carries each look's own shared part. It carries only the
district's AVERAGE over its looks, so given the field a look still varies by about single - shared x (sum of squared look shares), not single - shared.
With a few looks per district that is close to single, so the right weight is close to 1. The fixed weight overstates the information of each look,
up to 20 times in set 27 where the shared part is 95% of single, and coverage fell in the same order as the weights (sets 24, 25/26, 27).
Everything else is model_final.py unchanged (calibrated shared error, err_size ~ LogNormal(0, calibration log SD / 2), guided recording field)."""
import model_final
from model_final import *  # noqa: F403

model_final.LOOK_WT = False
build = model_final.build
