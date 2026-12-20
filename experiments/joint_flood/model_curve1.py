"""model_cap85.py with the height-bin ('curve') term at weight 1 per flooded pixel, i.e. the full multinomial of each district's flooded pixels over its height bins.

Reason (16 Dec 2026): BIN_WEIGHT = 20 per district-event was chosen when model.py was written, not derived. It counts at most 20 flooded pixels per look, so it is
a down-weighting (at most 1 per pixel). In the simulator the bin split is exactly multinomial given the district total, so weight 1 is the exact likelihood there.
On real data pixels are clustered and weight 1 would overcount: there the next step is a Dirichlet-multinomial with its concentration estimated (multinomial as the limit).
Everything else is model_cap85.py unchanged."""
import model_final
from model_final import *  # noqa: F403

model_final.WT_CAP = 0.85
model_final.BIN_WEIGHT = None
build = model_final.build
