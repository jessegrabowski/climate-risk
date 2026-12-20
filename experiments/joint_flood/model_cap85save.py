"""model_cap85 unchanged, plus storage only: 100 draws of every free parameter and of s, level, kappa, log_lam (SAVE_POST, read by simulate.py), so the
level-against-slope correlation can be read (17 Dec, set 29)."""
import model_final
from model_final import *  # noqa: F403

model_final.WT_CAP = 0.85
build = model_final.build
SAVE_POST = True
