"""Form d (model_recurtot.py) by plain sums, one district at a time: used by check_recurfix.py."""
import numpy as np
from conv_op import conv_core


def direct_satellite(g, d, seen, log_ev, rec, kappa, phi):
    back = np.full(len(g["c"]), -1)
    back[seen] = np.arange(len(seen))
    ev, K, n, e = back[g["ev_d"]], np.asarray(d["K_ev"], float), g["ev_n"].astype(float), np.exp(log_ev)
    total = conv_core(K, n * e[ev], n * rec[ev], kappa)[0].sum()
    for q in range(len(seen)):
        j = ev == q
        Kt, Nt, ne = K[j].sum(), n[j].sum(), n[j].sum() ** 2 / (n[j] ** 2).sum()
        for sg, f in ((1, 1 / (1 - phi)), (-1, 1.0)):
            total += sg * conv_core(np.array([Kt]), np.array([Nt * e[q]]), np.array([Nt * rec[q]]), float(kappa * f * ne))[0][0]
    return total
