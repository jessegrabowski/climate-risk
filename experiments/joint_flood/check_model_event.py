"""Light check of model_event.py: builds, gives finite values, and with the event effect at zero its satellite term equals the guided model's. No fit."""
import sys
import numpy as np
sys.path.insert(0, "experiments/joint_flood")
import model_event as me
import model_guided as mg
import simulate as sm
g = sm.geometry()
t, d, tr = sm.simulate(g, 21)
out = {}
for nm, mod in (("guided", mg), ("event", me)):
    m = mod.build(g, d, recording_field=True)
    ip = m.initial_point()
    f = m.compile_fn(m.replace_rvs_by_values([m["satellite"], m["curve"], m["log_lam"]]), inputs=m.value_vars, on_unused_input="ignore", point_fn=True)
    rng = np.random.default_rng(1)
    for n in ("e_z", "e_level", "e_beta", "e_rate"):
        ip[n] = rng.normal(size=ip[n].shape)
    out[nm] = f(ip)[0]
    print(nm, "parameters", sum(np.size(v) for v in ip.values()), "satellite", float(out[nm]), flush=True)
    if nm == "event":
        p = dict(ip)
        p["event_size_log__"] = np.array(np.log(1e-8))
        print("event effect switched off: difference from guided", float(f(p)[0] - out["guided"]))
        p["event_size_log__"] = np.array(0.0)
        p["e_event"] = rng.normal(size=p["e_event"].shape)
        print("finite with random event effects", np.isfinite(f(p)[0]), float(f(p)[0]))
