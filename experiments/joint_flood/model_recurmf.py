"""18 Dec, model_recurmx.py with the centring completed: in the centred countries log_rec_d is the district's log recurring share itself (centred on the country level too).
A reparameterisation only (unit Jacobian). From model_recurmx.py: exact likelihood (conv_op.py) with mixed centring: district recurring shares centred in countries whose
looks are almost never empty (model_final.mixed_centred), non-centred elsewhere. A reparameterisation of model_recurex only. Everything else as model_recur."""
import model_final
import model_recur  # noqa: F401  (sets WT_CAP, LOW_BAND, RECUR, REC_FAST)
from model_final import *  # noqa: F403

model_final.REC_CENTRED = "mixedfull"
model_final.REC_EXACT = "op"
LOW_BAND = True
build = model_final.build
SAVE_POST = True
