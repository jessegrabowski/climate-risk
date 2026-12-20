"""17 Dec probe variant of model_recur.py (coordinator): centred district log recurring shares (same model). Everything else as model_recur."""
import model_final
import model_recur  # noqa: F401  (sets WT_CAP, LOW_BAND, RECUR, REC_FAST)
from model_final import *  # noqa: F403

model_final.REC_CENTRED = True
LOW_BAND = True
build = model_final.build
SAVE_POST = True
