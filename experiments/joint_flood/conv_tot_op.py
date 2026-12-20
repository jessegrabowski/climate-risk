"""Law of a district's TOTAL flooded pixel-views, for model_recurtot.py (19 Dec 2026). Same law as conv_op.py (negative-binomial event part + Poisson recurring part),
with two differences: the shape k is one number per district, and the sum over the event count j is not taken from 0 to K (totals reach 100,000s) but from its largest
term outwards, until terms are below exp(-45) of the largest. For k < 1 the terms can have a second peak at j = 0; then j = 0 .. sqrt(K + 1) + 2 is always summed too.
What is left out is below 1e-15 of the sum. Checked against the full sum and against mpmath in check_recurtot.py.

Where the largest term is: ratio of neighbouring terms r(j) = (j - 1 + k)(K - j + 1) A / j, A = q / mu_rec, q = mu_ev / (k + mu_ev); r(j) = 1 is a quadratic in j. For k >= 1
the terms have one peak. For k < 1, r(j) falls for j > sqrt(K + 1), so there is at most one peak beyond the block that is always summed.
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

CUT = 45.0


@numba.njit(cache=False, error_model="numpy")
def digam(x):
    r = 0.0
    while x < 10.0:
        r -= 1.0 / x
        x += 1.0
    f = 1.0 / (x * x)
    return r + math.log(x) - 0.5 / x - f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))))


@numba.njit(cache=False, error_model="numpy")
def tot_core(K, me, mr, kv):
    L = K.shape[0]
    lp, de, dr, dk = np.empty(L), np.empty(L), np.empty(L), np.empty(L)
    for i in range(L):
        Ki, a, b, k = int(K[i]), me[i], mr[i], kv[i]
        if not (a > 0.0 and b > 0.0 and k > 0.0 and math.isfinite(a) and math.isfinite(b) and math.isfinite(k)):
            lp[i] = de[i] = dr[i] = dk[i] = np.nan  # rejected by the sampler
            continue
        lkp = math.log(k + a)
        lk = math.log(k)
        lq, lmr = math.log(a) - lkp, math.log(b)
        t0 = k * (lk - lkp) + Ki * lmr - b - math.lgamma(Ki + 1.0)  # j = 0
        block = min(Ki, int(math.sqrt(Ki + 1.0)) + 2) if k < 1.0 else 0  # j = 0 .. block always summed
        m, s, sj, sh, h, t = t0, 1.0, 0.0, 0.0, 0.0, t0
        for j in range(1, block + 1):
            h += 1.0 / (j - 1 + k)
            t += math.log((j - 1 + k) / j * (Ki - j + 1)) + lq - lmr
            if t > m:
                sc = math.exp(m - t)
                s, sj, sh, m = s * sc + 1.0, sj * sc + j, sh * sc + h, t
            else:
                e = math.exp(t - m)
                s, sj, sh = s + e, sj + e * j, sh + e * h
        if Ki > block:
            B, c = Ki + 2.0 - k - b * math.exp(-lq), (k - 1.0) * (Ki + 1.0)  # peak: x^2 - B x - c = 0
            disc = B * B + 4.0 * c
            if disc <= 0.0:
                x = 0.0
            elif B >= 0.0:
                x = 0.5 * (B + math.sqrt(disc))
            else:
                x = 2.0 * c / (math.sqrt(disc) - B)
            p = min(max(int(x), block + 1), Ki)
            tp = t0 + math.lgamma(p + k) - math.lgamma(k) - math.lgamma(p + 1.0) + p * (lq - lmr) + math.lgamma(Ki + 1.0) - math.lgamma(Ki - p + 1.0)
            hp = digam(p + k) - digam(k)
            if tp > m:
                sc = math.exp(m - tp)
                s, sj, sh, m = s * sc + 1.0, sj * sc + p, sh * sc + hp, tp
            else:
                e = math.exp(tp - m)
                s, sj, sh = s + e, sj + e * p, sh + e * hp
            for up in (True, False):
                t, h, j = tp, hp, p
                while True:
                    if up:
                        if j >= Ki:
                            break
                        j += 1
                        h += 1.0 / (j - 1 + k)
                        step = math.log((j - 1 + k) / j * (Ki - j + 1)) + lq - lmr
                    else:
                        if j <= block + (0 if block else 1):  # next would be j - 1; stop after block + 1 (k < 1) or 1, j = 0 is in already
                            break
                        step = -(math.log((j - 1 + k) / j * (Ki - j + 1)) + lq - lmr)
                        h -= 1.0 / (j - 1 + k)
                        j -= 1
                        if j <= block:
                            break
                    t += step
                    if t > m:
                        sc = math.exp(m - t)
                        s, sj, sh, m = s * sc + 1.0, sj * sc + j, sh * sc + h, t
                    else:
                        e = math.exp(t - m)
                        s, sj, sh = s + e, sj + e * j, sh + e * h
                        if t < m - CUT and step < 0.0:
                            break
        lp[i] = m + math.log(s)
        Ej, Eh = sj / s, sh / s
        de[i] = Ej / a - (k + Ej) / (k + a)
        dr[i] = (Ki - Ej) / b - 1.0
        dk[i] = Eh + lk - lkp + 1.0 - (k + Ej) / (k + a)
    return lp, de, dr, dk


class TotNBPois(Op):
    """Inputs: K, mu_ev, mu_rec, k (all vectors). Outputs: log P, d/d mu_ev, d/d mu_rec, d/d k; only the first is meant to be differentiated."""

    __props__ = ()

    def make_node(self, K, me, mr, k):
        return Apply(self, [pt.as_tensor_variable(x).astype("float64") for x in (K, me, mr, k)], [pt.dvector() for _ in range(4)])

    def perform(self, node, inputs, outputs):
        for o, r in zip(outputs, tot_core(*(np.asarray(x, "f8") for x in inputs))):
            o[0] = r

    def connection_pattern(self, node):
        return [[False] * 4, [True] * 4, [True] * 4, [True] * 4]

    def L_op(self, inputs, outputs, output_grads):
        g = output_grads[0]
        if isinstance(g.type, DisconnectedType):
            return [DisconnectedType()() for _ in inputs]
        return [DisconnectedType()(), g * outputs[1], g * outputs[2], g * outputs[3]]


SOURCE_KEY = int(hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], 16)  # as in conv_op.py: the compiled copy on disk follows this file


@register_funcify_default_op_cache_key(TotNBPois)
def _numba_tot(op, node, **kwargs):
    @numba.njit
    def tot(K, me, mr, k):
        return tot_core(K, me, mr, k)

    return tot, SOURCE_KEY


tot_nb_pois = TotNBPois()
