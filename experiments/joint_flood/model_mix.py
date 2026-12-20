"""model_cap85.py (look weights with the shared part capped at 0.85 of the single-look spread) plus a heavier-tailed event size per look.

Event size = two-part gamma mixture with mean 1: shape kappa with weight 1 - omega, shape kappa x h with weight omega. omega ~ Beta(1, 19) (mean 0.05,
most mass near 0), h ~ Beta(2, 3) (mean 0.4). omega = 0 is model_cap85 exactly, so this is an expansion with shrinkage, not a switch (coordinator, 15 Dec 2026).
Reason: real satellite looks have a tail as heavy as set 23's with fewer empty looks than gamma gives at the same spread (tail_check.py)."""
import model_final
from model_final import *  # noqa: F403

model_final.WT_CAP = 0.85
model_final.MIX = True
build = model_final.build
