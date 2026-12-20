"""model_curve1.py unchanged, plus 100 saved draws of every free parameter and the district rates (post_*.npz); the error field and rate prediction are rebuilt from them afterwards.

Reason (16 Dec 2026): the shift check at the truth peaks at Thailand's true level, yet model_curve1 on set 27 sits at +0.28. The saved draws let the same check run
at posterior draws, and let guide_check.py test the guide at posterior points. SAVE_PARTS adds Deterministics only; the density is unchanged."""
import model_final
from model_final import *  # noqa: F403

model_final.WT_CAP = 0.85
model_final.BIN_WEIGHT = None
SAVE_POST = True  # read by simulate.py; SAVE_PARTS stays off (16 Dec 10:1x: the stored Deterministics added about 0.3 GB and the first run was killed by a system-wide out-of-memory event)
build = model_final.build
