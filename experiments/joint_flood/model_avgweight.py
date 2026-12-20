"""model_final.py with the look weight that matches what the error field carries.

The field is the error of a district's weighted average over its looks (look shares lw). Given it, look l still varies by its own part plus the shared part
minus what the average already holds: shared x (1 - 2 lw_l + sum lw^2). So wt_l = (1/mu + single) / (1/mu + single - shared x (2 lw_l - sum lw^2)).
With one look this is the old fixed weight (model_final); with many looks it goes to 1 (model_noweight).
15 Dec 2026, set 27: fixed weights covered seen districts .82, no weights .93."""
import model_final
from model_final import *  # noqa: F403

model_final.LOOK_WT = "avg"
build = model_final.build
