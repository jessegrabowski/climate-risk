"""19 Dec 2026, approved by Jan ("Yes, fix the weights now"): model_recurpc (one spread of recurring shares per country) with two changes. Earlier models are unchanged.

1. FORM D INSTEAD OF THE LOOK WEIGHTS. Every look counts once. One factor per district corrects the precision of its total:
       sum over looks log f(K_e | n_e x event share, n_e x recurring share, kappa)
       + log f(K_tot | same sums over looks, shape kappa x neff / (1 - phi)) - log f(K_tot | ..., shape kappa x neff)
   f = negative-binomial event part + Poisson recurring part (exact: conv_op.py per look, conv_tot_op.py for totals); K_tot = flooded pixel-views over all looks;
   neff = (sum n)^2 / sum n^2; phi = shared part of the single-look variance, at most 0.85 (the calibration and the cap already agreed for the weights).
   Why: the error field carries the shared part of the event sizes, so given the field a district's AVERAGE varies only by the part not shared, while its single looks still
   vary by the full 1 / kappa. The weights gave the average the right precision, but also multiplied the evidence of empty looks, of the shape of the counts and of
   recurring water, which has no event size. The factor touches the total only, and the event part only.
   It is exact when a district's looks are equally large (neff / looks is 1.00 at the 10th, 50th and 90th percentile here); with one look it is the look's law at kappa / (1 - phi).
   The old weights still set the guide variance, which shapes the sampler's path and not the model.
2. PRIOR ON THE MEDIAN RECURRING LEVEL. The country's median share per look ~ HalfNormal(0.01) (model_recurpc put the same prior on the mean, = median x exp(spread^2 / 2);
   a very large spread then cost nothing, because nearly every district could sit at zero). rec_level is still the implied mean. Prior draws: prior_median.py.

Not changed: the calibration of the shared error on total counts and the height-bin term (both known to be questionable with recurring water; coordinator, 19 Dec).
Check: check_recurtot.py.
"""
import model_final
import model_recur  # noqa: F401  (sets WT_CAP, LOW_BAND, RECUR, REC_FAST)
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from conv_op import conv_nb_pois
from conv_tot_op import tot_nb_pois
from model_final import *  # noqa: F403

model_final.REC_CENTRED = "mixedfull"
model_final.REC_EXACT = "op"
model_final.REC_SPREAD = "country"
LOW_BAND = True
SAVE_POST = True


def shared_part(shared):
    """phi: shared over single-look variance, from the calibration, at most WT_CAP."""
    return min(shared["shared"] / shared["single"], model_final.WT_CAP)


def district_sums(K, n, ev, nd):
    Nt = np.bincount(ev, n, nd)
    return np.bincount(ev, K, nd), Nt, Nt**2 / np.bincount(ev, n * n, nd)


def form_d(K, logn, log_ev, rec, ev, kappa, wt):
    """Stands in for conv_op.negbin_rec_conv (same arguments; wt is not used). log_ev: log(event share) + error field per district, rec: recurring share per district."""
    K, n = np.asarray(K, float), np.exp(logn)
    model = pm.modelcontext(None)
    nd = int(ev.max()) + 1
    Kt, Nt, neff = district_sums(K, n, ev, nd)
    assert (np.bincount(ev, minlength=nd) > 0).all()  # every seen district has a look
    phi = model.phi = shared_part(model.shared)
    sh = pt.exp(log_ev)
    looks = conv_nb_pois(K, pt.exp(logn + log_ev[ev]), n * rec[ev], kappa)[0].sum()
    total = lambda k: tot_nb_pois(Kt, Nt * sh, Nt * rec, k * neff)[0].sum()  # noqa: E731
    return looks + total(kappa / (1 - phi)) - total(kappa)


def build(g, d, **kw):
    old = model_final._conv
    model_final._conv = lambda: form_d
    try:
        model = model_final.build(g, d, **kw)
    finally:
        model_final._conv = old
    # replace the prior on the mean level by one on the median level (density in log median: half-normal at the median, plus the log Jacobian)
    p = model["rec_level_prior"]
    model.potentials.remove(p)
    del model.named_vars["rec_level_prior"]
    with model:
        med = model["rec_logmed"]
        pm.Deterministic("rec_median", pt.exp(med))
        pm.Potential("rec_median_prior", (pm.logp(pm.HalfNormal.dist(model_final.REC_SD), pt.exp(med)) + med).sum())
    return model
