"""Exact law of one satellite look under option B, as a custom PyTensor operation (17 Dec 2026, coordinator's choice (b)).

A look's flooded pixel-views K = event part + recurring part, event part ~ negative binomial (mean mu_ev, shape kappa), recurring part ~ Poisson(mu_rec):
    P(K) = sum over j = 0..K of NB(j | mu_ev, kappa) x Pois(K - j | mu_rec).
The sum is taken look by look in a loop (numba), term by term with an updated log term, so no large matrices are built (negbin_rec_exact in model_final.py builds
padded matrices and needs more than 4 GB on set 29). Every term is kept: the result is the exact sum, up to floating-point rounding.

Gradient, written by hand: with weights w_j = term_j / sum (so E[.] is the weighted mean over j),
    d log P / d mu_ev  = E[j] / mu_ev - (kappa + E[j]) / (kappa + mu_ev)
    d log P / d mu_rec = (K - E[j]) / mu_rec - 1
    d log P / d kappa  = E[h_j] + log(kappa / (kappa + mu_ev)) + 1 - (kappa + E[j]) / (kappa + mu_ev),  h_j = digamma(j + kappa) - digamma(kappa) = sum_{m<j} 1 / (m + kappa)
Outputs: log P per look and the three derivatives per look; only the first output is meant to be differentiated.
The same numba function serves PyTensor's Python mode (perform) and its numba backend (used by nutpie).
"""

import hashlib
import math
from pathlib import Path

import numba
import numpy as np
import pytensor.tensor as pt
from pytensor.gradient import DisconnectedType
from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from pytensor.link.numba.dispatch.basic import register_funcify_default_op_cache_key


# error_model="numpy" (19 Dec): a division by zero (a look's mean underflowing to 0 at an extreme trial point) gives inf or nan, which the sampler rejects, instead of
# raising. numba does not free the arrays of a function that raises: each raise lost 3 MB, which is the likely cause of three out-of-memory kills.
@numba.njit(cache=False, fastmath=False, error_model="numpy")
def conv_core(K, me, mr, k):
    L = K.shape[0]
    lp, de, dr, dk = np.empty(L), np.empty(L), np.empty(L), np.empty(L)
    kmax = 0
    for i in range(L):
        kmax = max(kmax, int(K[i]))
    logint = np.empty(kmax + 2)  # log of integers 0..kmax+1 (entry 0 unused)
    logint[0] = 0.0
    for i in range(1, kmax + 2):
        logint[i] = math.log(i)
    lk = math.log(k)
    for i in range(L):
        Ki = int(K[i])
        a, b = me[i], mr[i]
        lkp = math.log(k + a)
        lq = math.log(a) - lkp
        lmr = math.log(b)
        t = k * (lk - lkp) + Ki * lmr - b - math.lgamma(Ki + 1.0)  # j = 0: NB(0) Pois(K)
        m, s, sj, sh, h = t, 1.0, 0.0, 0.0, 0.0
        for j in range(1, Ki + 1):
            h += 1.0 / (j - 1 + k)
            t += math.log(j - 1 + k) - logint[j] + lq - lmr + logint[Ki - j + 1]
            if t > m:
                sc = math.exp(m - t)
                s, sj, sh, m = s * sc + 1.0, sj * sc + j, sh * sc + h, t
            else:
                e = math.exp(t - m)
                s += e
                sj += e * j
                sh += e * h
        lp[i] = m + math.log(s)
        Ej, Eh = sj / s, sh / s
        de[i] = Ej / a - (k + Ej) / (k + a)
        dr[i] = (Ki - Ej) / b - 1.0
        dk[i] = Eh + lk - lkp + 1.0 - (k + Ej) / (k + a)
    return lp, de, dr, dk


class ConvNBPois(Op):
    """Inputs: K (counts, float vector), mu_ev (vector), mu_rec (vector), kappa (scalar). Outputs: log P per look, d/d mu_ev, d/d mu_rec, d/d kappa per look."""

    __props__ = ()

    def make_node(self, K, me, mr, k):
        K, me, mr = (pt.as_tensor_variable(x).astype("float64") for x in (K, me, mr))
        k = pt.as_tensor_variable(k).astype("float64")
        return Apply(self, [K, me, mr, k], [pt.dvector() for _ in range(4)])

    def perform(self, node, inputs, outputs):
        K, me, mr, k = inputs
        res = conv_core(np.asarray(K, "f8"), np.asarray(me, "f8"), np.asarray(mr, "f8"), float(k))
        for o, r in zip(outputs, res):
            o[0] = r

    def connection_pattern(self, node):
        return [[False] * 4, [True] * 4, [True] * 4, [True] * 4]

    def L_op(self, inputs, outputs, output_grads):
        g = output_grads[0]
        if isinstance(g.type, DisconnectedType):
            return [DisconnectedType()() for _ in inputs]
        return [DisconnectedType()(), g * outputs[1], g * outputs[2], (g * outputs[3]).sum()]


# PyTensor keeps compiled functions on disk under a key that does not see this file's code: on 19 Dec the corrected loop was not used, the copy of 17 Dec was loaded
# instead. The number returned with the function becomes part of the key, so any change to this file gives a new compiled copy.
SOURCE_KEY = int(hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], 16)


@register_funcify_default_op_cache_key(ConvNBPois)
def _numba_conv(op, node, **kwargs):
    @numba.njit
    def conv(K, me, mr, k):
        return conv_core(K, me, mr, k.item())

    return conv, SOURCE_KEY


conv_nb_pois = ConvNBPois()


def negbin_rec_conv(K, logn, log_ev, rec, ev, kappa, wt):
    """Same law as negbin_rec_exact (model_final.py), computed look by look: sum over looks of wt x log P(K)."""
    K = np.asarray(K, float)
    wt = np.asarray(wt, float) * np.ones(len(K))
    mu_e = pt.exp(logn + log_ev[ev])
    mu_r = np.exp(logn) * rec[ev]
    return (wt * conv_nb_pois(K, mu_e, mu_r, kappa)[0]).sum()
