"""20 Dec 2026, approved by Jan ("Flood, Decision 1: yes"): model_recurtot with the satellite error field corrected in size and in shape. Fix 1 of at most 2. Earlier models are unchanged.

1. SIZE. The shared error is calibrated on the looks of countries without recurring water only. Countries left out: those whose looks are almost never empty, by the data-only rule that
   already exists (model_final.mixed_centred), never by name. Recurring water is the same in every look, so counts that contain it look less uneven than the events are (set 29: shared
   part 2.06 against 4.62 drawn). All districts still get their own error, from the size and reach measured on the others. If the rule leaves no country, or too few pairs to measure
   (under MIN_LOOKS looks), all looks are used, as before.
2. SHAPE. The log error is the log of a gamma average with mean 1 and the same variance, instead of a normal (log_gamma_avg.py). The correlation between districts (of the normal scores)
   is unchanged. err_size multiplies the standard deviation of the average, as before.

How it is built: model_final.build is used with two lines replaced (each checked to occur exactly once) and its calibration step wrapped. Check: check_recurfix.py."""
import inspect

import model_final
import model_recurtot
import numpy as np
import pytensor.tensor as pt
from log_gamma_avg import log_gamma_average

LOW_BAND = True
SAVE_POST = True
MIN_LOOKS = 2000
# two replacements in model_final.build: the loop collects the calibrated normal part of every landmass, and one operation then gives all districts their shape
SWAPS = {
    "size * pt.dot(a, e_err[at : at + a.shape[1]]) - 0.5 * size**2 * evar[i])": "pt.dot(a, e_err[at : at + a.shape[1]]))",
    """        gap = np.flatnonzero(g["n_obs"] < 1)\n""": """        err = _average_error(err, size, evar)\n        gap = np.flatnonzero(g["n_obs"] < 1)\n""",
}


def average_error(x, size, evar):
    """x: normal with variance evar (per district). Returns the log error of shape log-gamma, variance of the average size^2 x evar."""
    sd = np.sqrt(np.maximum(evar, 1e-12))
    return log_gamma_average(x / sd, 2 * pt.log(size) + 2 * np.log(sd))


def calibration_looks(g, K):
    """True for looks used to measure the shared error, and the countries left out."""
    seen = np.flatnonzero(g["n_obs"] >= 1)
    cen = model_final.mixed_centred(g, dict(K_ev=K), seen)
    out = np.unique(g["c"][seen][cen])
    use = ~np.isin(g["c"][g["ev_d"]], out)
    if use.sum() < MIN_LOOKS:
        return np.ones(len(use), bool), []
    return use, [str(g["isos"][k]) for k in out]


def shared_error(g, K_ev, **kw):
    """model_final.shared_error with the calibration run on the chosen looks; everything after it (weights, reach, covariance of the districts' averages) uses all looks."""
    use, left = calibration_looks(g, np.asarray(K_ev))
    inner = model_final.calibrate

    def on_subset(g_, K_):
        sub = dict(g_, **{k: np.asarray(g_[k])[use] for k in ("ev_d", "ev_n", "ev_e")})
        return inner(sub, np.asarray(K_)[use])

    model_final.calibrate = on_subset
    try:
        A, var, wt, info = ORIGINAL(g, K_ev, **kw)
    finally:
        model_final.calibrate = inner
    return A, var, wt, info | dict(left_out=left, looks_used=int(use.sum()), by_km_note="by_km is on all looks; the calibration's own values are in calib")


ORIGINAL = model_final.shared_error


def _corrected_build():
    src = inspect.getsource(model_final.build)
    for a, b in SWAPS.items():
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    space = model_final.__dict__ | dict(_average_error=average_error, shared_error=shared_error, _conv=lambda: model_recurtot.form_d)
    exec(compile(src, "model_recurfix.build", "exec"), space)  # noqa: S102
    return space["build"]


def build(g, d, **kw):
    old = model_final.build
    model_final.build = _corrected_build()
    try:
        return model_recurtot.build(g, d, **kw)
    finally:
        model_final.build = old
