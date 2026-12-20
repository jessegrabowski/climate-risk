"""Log of a gamma-distributed average with mean 1 and variance v, as a function of a standard normal score u: err = log(G^-1(Phi(u); shape 1/v, scale v)) (20 Dec 2026).

Why: the model's log error was Normal(-v/2, v). The average of a few very uneven events has a long LOWER tail on the log scale (most looks small), which a normal of that size does not
have; districts whose looks were all small were then read as districts with a low rate. Here the score u keeps the calibrated correlation between districts, and only the shape changes.
v -> 0 gives back the normal. Mean of exp(err) is 1 for every v, as before.

Computation: h(u, log v) = err / sqrt(v) on a regular grid (u -10..10, v 1e-4..60, solved in logs), interpolated by a bicubic B-spline, so value and gradient belong to the same smooth
function. Below v = 1e-4 the grid's edge value is used (a normal to within 0.004 SD); u beyond +-10 is held at the edge, where the standard normal prior carries the gradient."""
import functools
import hashlib
from pathlib import Path

import numba
import numpy as np
import pytensor.tensor as pt
from pytensor.link.numba.dispatch.basic import register_funcify_default_op_cache_key
from pytensor.gradient import DisconnectedType
from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from scipy.interpolate import make_interp_spline
from scipy.special import gammainc, gammaincc, gammaln, log_ndtr

U0, U1, DU = -10.0, 10.0, 0.05
L0, L1, DL = float(np.log(1e-4)), float(np.log(60.0)), 0.05


def log_quantile(u, v):
    """Exact (Newton in y = log x on the log of the smaller tail, safeguarded by bisection); numpy, any shape."""
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    a = 1 / v
    low = u < 0  # solve on the lower tail for u < 0, on the upper one otherwise
    target = np.where(low, log_ndtr(u), log_ndtr(-u))
    lga = gammaln(a + 1)

    def tail(y):  # log of lower / upper tail of x = e^y in gamma(shape a, scale 1)
        x = np.exp(y)
        with np.errstate(divide="ignore", over="ignore"):
            lo = np.where(x < 1e-8 * (a + 1), a * y - lga, np.log(gammainc(a, x)))
            return np.where(low, lo, np.log(gammaincc(a, x)))

    first = (target + lga) / a  # exact where x is small
    lo, hi = np.minimum(np.where(low, first, np.log(a) - 1) - 1, np.log(a) - 12 * np.sqrt(v) - 1), np.log(a + 60 * np.sqrt(a) + 120)
    for _ in range(70):
        mid = (lo + hi) / 2
        up = np.where(low, tail(mid) < target, tail(mid) > target)
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return (lo + hi) / 2 + np.log(v)


@functools.lru_cache(1)
def coefficients():
    u, lv = np.arange(U0, U1 + DU / 2, DU), np.arange(L0, L1 + DL, DL)
    t = log_quantile(u[:, None], np.exp(lv)[None, :]) / np.exp(lv / 2)[None, :]

    def uniform(y):  # coefficients of the uniform cubic B-spline through y (natural ends), along axis 0: (c[i-1] + 4 c[i] + c[i+1]) / 6 = y[i]
        s = make_interp_spline(np.arange(len(y)), y, k=3)
        n = len(y)
        d2 = s.derivative(2)(np.array([0.0, n - 1]))
        A = np.zeros((n + 2, n + 2))
        i = np.arange(n)
        A[i + 1, i], A[i + 1, i + 1], A[i + 1, i + 2] = 1 / 6, 4 / 6, 1 / 6
        A[0, :3], A[-1, -3:] = [1, -2, 1], [1, -2, 1]
        return np.linalg.solve(A, np.concatenate([d2[:1], y, d2[1:]]))

    return uniform(uniform(t).T).T


@numba.njit
def spline_core(u, lv, C, u0, du, l0, dl):
    """err, d err / d u, d err / d log v per district: the bicubic B-spline times sqrt(v). Outside the grid the edge value of the spline is held (derivative 0)."""
    n, nu, nv = len(u), C.shape[0] - 2, C.shape[1] - 2
    o, gu, gv = np.empty(n), np.empty(n), np.empty(n)
    bu, cu, bv, cv = np.empty(4), np.empty(4), np.empty(4), np.empty(4)
    for d in range(n):
        ks, ins = [0, 0], [1.0, 1.0]
        for w, (x, x0, dx, m, b, c) in enumerate(((u[d], u0, du, nu, bu, cu), (lv[d], l0, dl, nv, bv, cv))):
            z = (x - x0) / dx
            if not (0.0 <= z <= m - 1.0):
                ins[w] = 0.0
                z = min(max(z, 0.0), m - 1.0)
            k = min(int(z), m - 2)
            f = z - k
            b[0], b[1], b[2], b[3] = (1 - f) ** 3 / 6, (3 * f**3 - 6 * f**2 + 4) / 6, (-3 * f**3 + 3 * f**2 + 3 * f + 1) / 6, f**3 / 6
            c[0], c[1], c[2], c[3] = -0.5 * (1 - f) ** 2, 1.5 * f**2 - 2 * f, -1.5 * f**2 + f + 0.5, 0.5 * f**2
            ks[w] = k
        s = su = sv = 0.0
        for i in range(4):
            for j in range(4):
                t = C[ks[0] + i, ks[1] + j]
                s += bu[i] * bv[j] * t
                su += cu[i] * bv[j] * t
                sv += bu[i] * cv[j] * t
        r = np.exp(0.5 * lv[d])
        o[d], gu[d], gv[d] = s * r, su / du * ins[0] * r, (sv / dl * ins[1] + 0.5 * s) * r
    return o, gu, gv


class LogGammaAverage(Op):
    """Inputs: u, log v (vectors), coefficient table. Outputs: err, d err / d u, d err / d log v; only the first is meant to be differentiated."""

    __props__ = ()

    def make_node(self, u, lv, C):
        return Apply(self, [pt.as_tensor_variable(x).astype("float64") for x in (u, lv, C)], [pt.dvector() for _ in range(3)])

    def perform(self, node, inputs, outputs):
        for o, r in zip(outputs, spline_core(*(np.ascontiguousarray(x, "f8") for x in inputs), U0, DU, L0, DL)):
            o[0] = r

    def connection_pattern(self, node):
        return [[True] * 3, [True] * 3, [False] * 3]

    def L_op(self, inputs, outputs, output_grads):
        g = output_grads[0]
        if isinstance(g.type, DisconnectedType):
            return [DisconnectedType()() for _ in inputs]
        return [g * outputs[1], g * outputs[2], DisconnectedType()()]


SOURCE_KEY = int(hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], 16)  # as in conv_op.py: the compiled copy on disk follows this file


@register_funcify_default_op_cache_key(LogGammaAverage)
def _numba_lga(op, node, **kwargs):
    @numba.njit
    def lga(u, lv, C):
        return spline_core(u, lv, C, U0, DU, L0, DL)

    return lga, SOURCE_KEY


def log_gamma_average(u, log_v):
    """Symbolic version; u and log_v are vectors."""
    return LogGammaAverage()(u, log_v, coefficients())[0]
