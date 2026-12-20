"""DIAGNOSTIC ONLY (uses the true value, never for real data): model_final.py on simulated set 27 with err_size held at the value that gives the TRUE shared
size 6.2 on the calibrated 5.222, i.e. sqrt(6.2 / 5.222) = 1.0897, prior log SD 0.02. Question (15 Dec 2026): does set 27 cover once the shared size is right?
If yes, the fix is a better size estimate; if no, the structure itself (look weights, landmass-wide errors) is short above the real point."""
import numpy as np

import model_final
from model_final import *  # noqa: F403

model_final.SIZE_MU = float(np.log(np.sqrt(6.2 / 5.222)))
model_final.SIZE_SD = 0.02
build = model_final.build
