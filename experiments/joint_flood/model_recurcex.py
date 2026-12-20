"""17 Dec probe variant of model_recur.py (coordinator): both: centred shares and the exact likelihood. Everything else as model_recur."""
import model_final
import model_recur  # noqa: F401  (sets WT_CAP, LOW_BAND, RECUR, REC_FAST)
from model_final import *  # noqa: F403

model_final.REC_CENTRED = True
model_final.REC_EXACT = "op"  # 17 Dec: look by look (conv_op.py), coordinator choice (b)
LOW_BAND = True
build = model_final.build
SAVE_POST = True
