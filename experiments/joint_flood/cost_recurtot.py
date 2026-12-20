"""model_recurtot compiled as in a fit (nutpie, numba): starting points finite, seconds per gradient, memory. No sampling."""
import sys, time, ctypes, gc
sys.path.insert(0, "experiments/joint_flood")
import importlib
import numpy as np, nutpie, rec_start, model_final as mf, simulate as sim
from conv_op import conv_core
from conv_tot_op import tot_core
def mem():
    s = open("/proc/self/status").read().split("\n")
    return " ".join(x.replace("\t", "") for x in s if x.startswith(("RssAnon", "VmHWM")))
mm = importlib.import_module(sys.argv[1]); g = sim.geometry(); _, d, _ = sim.simulate(g, 29); seen = np.flatnonzero(g["n_obs"] >= 1)
m = mm.build(g, d, recording_field=True); print("built", mem(), flush=True)
t = time.time(); c = nutpie.compile_pymc_model(m, backend="numba", var_names=[v.name for v in m.free_RVs + m.deterministics])
c, est, sets = rec_start.with_starts(c, m, g, d, mf.mixed_centred(g, d, seen), seen, seed=1); print(f"compiled in {time.time()-t:.0f} s", mem()); gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0); print("after release", mem(), "| dimensions", c.n_dim, flush=True)
off = rec_start.offsets(m); raw = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint64, *[ctypes.c_void_p] * 4)(c.compiled_logp_func.address)
def lib(x):
    gr, lp = np.zeros(c.n_dim), np.zeros(1)
    code = raw(c.n_dim, x.ctypes.data, gr.ctypes.data, lp.ctypes.data, c.user_data.ctypes.data)
    return lp[0] if code == 0 else np.nan, gr
for j in range(4):
    x = c.initial_point_func(j); print(j, "start finite", bool(np.isfinite(x).all()), "medians (log)", x[slice(*off["rec_logmed"])].round(2).tolist(), flush=True)
    if lib: print("   log density", lib(x)[0], "gradient finite", bool(np.isfinite(lib(x)[1]).all()))
if lib:
    T = [];
    for _ in range(40): a = time.perf_counter(); lib(x); T.append(time.perf_counter() - a)
    print(f"seconds per gradient: median {np.median(T[5:]):.4f}, 10-90% {np.quantile(T[5:], [.1, .9]).round(4)}")
ev = np.full(len(g["c"]), -1); ev[seen] = np.arange(len(seen)); ev = ev[g["ev_d"]]; K, n = d["K_ev"].astype(float), g["ev_n"].astype(float); sh = (np.bincount(ev, K) + .3) / np.bincount(ev, n); Kt = np.bincount(ev, K)
for nm, f in (("looks", lambda: conv_core(K, n * sh[ev], n * 1e-3, .19)), ("totals, both laws", lambda: [tot_core(Kt, np.bincount(ev, n) * sh, np.bincount(ev, n) * 1e-3, np.full(len(Kt), k)) for k in (4., 25.)])):
    f(); a = time.perf_counter(); [f() for _ in range(10)]; print(f"   {nm}: {(time.perf_counter()-a)/10:.4f} s")
