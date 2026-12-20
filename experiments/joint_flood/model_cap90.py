"""model_final.py with the shared part inside the look weight capped at 0.90 of the single-look spread (stated in cc-status.md 15 Dec 21:05, before any run).

wt = (1/mu + single) / (1/mu + single - min(shared, 0.90 x single)). Reason: above about 0.85 of the single-look spread the shared part and the single-look spread
cannot be told apart in the calibration, and the weight becomes the difference of two nearly equal estimates (set 27). Below the cap nothing changes.
Sensitivity check only (the agreed cap is 0.85); never used to choose.
Everything else is model_final.py unchanged."""
import model_final
from model_final import *  # noqa: F403

model_final.WT_CAP = 0.90
build = model_final.build
