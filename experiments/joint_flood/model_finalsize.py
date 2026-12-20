"""model_final.py with a wide prior on the size of the shared satellite error: err_size ~ LogNormal(0, 0.5) instead of LogNormal(0, calibration log SD / 2).

Reason (15 Dec 2026): in set 27 (true shared size 6.2) the calibration gave 5.2 and the fit, with the narrow prior, 5.0; flooded districts seen by the satellite
were then covered in .80 of cases, Thailand .73. The range checks read the corrected size 8-19% low at true sizes 4.6-6.7, more than the calibration's own spread.
The wider prior lets the flood records decide the size, and carries its uncertainty into the rates. Everything else is model_final.py unchanged
(the look weights still use the calibrated single-look spread)."""
import model_final
from model_final import *  # noqa: F403

model_final.SIZE_SD = 0.5
build = model_final.build
