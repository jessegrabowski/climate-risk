"""
Task 13c, step 2 (check for step 4): would the model read a drought loss like Morocco 2022 as a shock?

Simulated sets in which Morocco's true 2022 drought part is as large as the recorded fall (ln -0.19 area, -0.52 yield, -0.71 production), on
its real hazards 1986-2024. Morocco's error scales are those of its recorded deviations in years without a dry season (SPEI > -0.5).
Everything else in the set stays as in ``simulate.py``.
    consistent: Morocco's multipliers are raised until 2022 fits, so its other dry years bring losses of the same order.
    alone:      only 2022 has that loss; in every other year Morocco responds like the typical country.
Sets, fixed before any run: per kind the two sets in which the needed multipliers are least unusual (smallest larger |z|): 5 and 14
(smooth), 12 and 18 (sharp), 7 and 4 (collapse).

``full <set> ...``  refits the whole model on one noise draw per set (consistent). Output: morocco/full_XX.json, draws_XX.npz
``quick <set> ...`` many noise draws per set and case: Morocco's own parameters are sampled against its data, the shared parameters come from
the fit of the unchanged set (sim_v8/draws_XX.npz) and are reweighted by Morocco's data. Output: morocco/quick_XX.json
"""

import importlib.util
import json
import sys

from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("simulate", Path(__file__).resolve().parent / "simulate.py")
sim = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sim)
jm = sim.jm
OUT = sim.RESULTS / "morocco"
TARGET, SCALE = (-0.19, -0.52), (0.096, 0.302)
REPEATS, WALKERS, STEPS, BURN = 100, 40, 6000, 2000


def setup(i: int, data: dict):
    """The unchanged set, the rows of Morocco, and its true drought part (now, mean of five lags) in both cases."""
    rng = np.random.default_rng(1300 + i)
    t = sim.truth(i, rng)
    y, g, _ = sim.make(t, data, rng)
    c = list(data["iso"]).index("MAR")
    r = np.flatnonzero(data["idx"] == c)
    at = int(np.flatnonzero(data["rows"]["year"].to_numpy()[r] == 2022)[0])
    x, dry = data["x"][r], np.maximum(0, -data["x"][r][:, :, 2])
    years = data["rows"]["year"].to_numpy()[r]
    parts, need = {"consistent": [], "alone": []}, []
    for k in range(2):
        long = (t["long"][k][0] + t["long"][k][1] * data["cov"][c, 1]) * dry
        f = sim.curve(x[:, :, k], t["curves"][k])
        base = np.exp(data["cov"][c] @ np.array(t["beta"][k]))
        m = (TARGET[k] - long[at, 0]) / f[at, 0]
        need.append(float(np.log(m / base) / t["m_sd"][k]))
        parts["consistent"].append(m * f + long)
        v = base * f + long
        for lag in range(6):  # 2022 itself, also where it is a lag of 2023 and 2024
            v[years - lag == 2022, lag] = TARGET[k]
        parts["alone"].append(v)
    parts = {n: np.stack(v, -1) for n, v in parts.items()}  # row, lag, outcome
    return t, y, g, c, r, at, parts, need


def noise(t: dict, n: tuple, rng: np.random.Generator) -> np.ndarray:
    z = rng.multivariate_normal([0, 0], [[1, t["rho"]], [t["rho"], 1]], n)
    return z / np.sqrt(rng.chisquare(t["nu"], n) / t["nu"])[..., None] * np.array(SCALE)


def outcome(t: dict, part: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Morocco's simulated deviations: repeat, row, outcome (year effects are part of the noise here: 0.005 to 0.03)."""
    rows = part.shape[0]
    year = rng.normal(size=(n, rows, 2)) * np.array(t["tau"])
    return part[:, 0] - t["kappa"] * part[:, 1:].mean(1) + rng.normal(0, t["a_sd"], (n, 1, 2)) + year + noise(t, (n, rows), rng)


def full(i: int, data: dict) -> None:
    path = OUT / f"full_{i:02d}.json"
    if path.exists() or sim.PAUSE.exists():
        return
    t, y, _, _, r, at, parts, need = setup(i, data)
    y[r] = outcome(t, parts["consistent"], 1, np.random.default_rng(1500 + i))[0]
    p = jm.sample(data, y, seed=100 + i, keep=4000)
    e = jm.effects(p, data["x"][r], data["idx"][r], data["cov"])[0]
    now = e[:, at].sum(-1)
    rhat, ess = jm.convergence(np.column_stack([now, e[:, at]]))
    np.savez(OUT / f"draws_{i:02d}.npz", **{k: v.astype(np.float32) if v.ndim and v.dtype.kind == "f" else v for k, v in p.items()})
    out = summary(now[None], y[r[at]].sum()[None]) | {
        "set": i, "kind": t["kind"], "need": need, "recorded": float(y[r[at]].sum()), "rhat": float(p["rhat"]), "worst": str(p["worst"]),
        "ess": float(p["ess"]), "n_above": int(p["n_above"]), "rhat_2022": rhat.tolist(), "ess_2022": ess.tolist(), "divergences": int(p["divergences"]),
    }  # fmt: skip
    path.write_text(json.dumps(out))
    print(json.dumps(out), flush=True)


def summary(now: np.ndarray, recorded: np.ndarray) -> dict:
    """now: repeat x draw, the estimated drought part of production in 2022; the truth is the same in every repeat."""
    true = sum(TARGET)
    med, lo, hi = np.median(now, 1), np.quantile(now, 0.055, 1), np.quantile(now, 0.945, 1)
    return {
        "true": true, "median": float(np.median(med)), "median_10_90": np.quantile(med, [0.1, 0.9]).tolist(), "mean": float(now.mean()),
        "lo": float(np.median(lo)), "hi": float(np.median(hi)), "inside": float(((lo <= true) & (true <= hi)).mean()),
        "truth_below": float((true < lo).mean()), "shock": float((med > 0.5 * true).mean()), "shock_strong": float((med > 0.25 * true).mean()),
        "two_readings": float(((((now / recorded[:, None]) > 0.75).mean(1) > 0.055) & (((now / recorded[:, None]) < 0.25).mean(1) > 0.055)).mean()),
    }  # fmt: skip


def quick(i: int, data: dict) -> None:
    path, store = OUT / f"quick_{i:02d}.json", sim.RESULTS / "sim_v8"
    if path.exists() or not (store / f"draws_{i:02d}.npz").exists():
        return
    t, _, _, c, r, at, parts, need = setup(i, data)
    p = {k: v.astype(float) for k, v in np.load(store / f"draws_{i:02d}.npz").items() if v.dtype.kind == "f"}
    bases, dry = jm.design(data["x"][r])
    n, nr, cov = len(p["nu"]), len(r), data["cov"][c]
    f, rest, prior_m, prior_s, sd_s, sd_a = [], [], [], [], [], []
    for k, o in enumerate(jm.KINDS):
        long = p[f"long_{o}"] @ np.array([1, cov[1]])
        f.append(p[f"coef_{o}"] @ (bases[k][0]).T - p["kappa"][:, None] * (p[f"coef_{o}"] @ bases[k][1].T))
        rest.append(p[f"year_{o}"][:, data["yidx"][r]] + long[:, None] * (dry[:, 0] - p["kappa"][:, None] * dry[:, 1]))
        ln_s = np.log(p[f"sigma_{o}"])
        prior_m.append(p[f"beta_{o}"] @ cov)
        prior_s.append(ln_s.mean(1))  # the saved draws lack these three; taken from the countries in the same draw
        sd_s.append(ln_s.std(1))
        sd_a.append(p[f"a_{o}"].std(1))
    f2022 = [p[f"coef_{o}"] @ bases[k][0][at] for k, o in enumerate(jm.KINDS)]
    long2022 = [(p[f"long_{o}"] @ np.array([1, cov[1]])) * dry[at, 0] for o in jm.KINDS]
    m_sd = [p[f"m_sd_{o}"] for o in jm.KINDS]
    from scipy.special import gammaln

    const = gammaln((p["nu"] + 2) / 2) - gammaln(p["nu"] / 2) - np.log(p["nu"]) - 0.5 * np.log(1 - p["rho"] ** 2)

    def logp(s, v, y):  # s: draw of the shared parameters; v[..., 0:2] a, 2:4 ln sigma, 4:6 standardised ln multiplier
        z, lp = [], nr * const[s]
        for k in range(2):
            m = np.exp(prior_m[k][s] + m_sd[k][s] * v[:, 4 + k])
            z.append((y[:, :, k] - sd_a[k][s, None] * v[:, k, None] - rest[k][s] - m[:, None] * f[k][s]) * np.exp(-v[:, 2 + k, None]))
            lp = lp - nr * v[:, 2 + k] - 0.5 * ((v[:, 2 + k] - prior_s[k][s]) / sd_s[k][s]) ** 2 - np.log(sd_s[k][s])
            lp = lp - 0.5 * v[:, k] ** 2 - 0.5 * v[:, 4 + k] ** 2
        rho, nu = p["rho"][s, None], p["nu"][s, None]
        q = (z[0] ** 2 - 2 * rho * z[0] * z[1] + z[1] ** 2) / (1 - rho**2)
        return lp - (nu[:, 0] + 2) / 2 * np.log1p(q / nu).sum(1)

    out = {"set": i, "kind": t["kind"], "need": need}
    for case, part in parts.items():
        rng = np.random.default_rng(1700 + i)
        y_all = outcome(t, part, REPEATS, rng)
        y = np.repeat(y_all, WALKERS, axis=0).astype(float)
        w = len(y)
        s = rng.integers(n, size=w)
        v = np.column_stack([rng.normal(size=(w, 2)), np.log(SCALE) + rng.normal(0, 0.3, (w, 2)), rng.normal(size=(w, 2))])
        lp, keep = logp(s, v, y), []
        for step in range(STEPS):
            v2, s2, kind = v.copy(), s, step % 6
            if kind == 0:
                s2 = rng.integers(n, size=w)
            elif kind in (1, 2):
                v2[:, 3 + kind] += rng.choice([0.1, 0.4, 1.5], size=w) * rng.normal(size=w)
            elif kind == 3:  # a multiplier drawn afresh from its prior, symmetric under the correction below
                j = rng.integers(4, 6, size=w)
                v2[np.arange(w), j] = rng.normal(size=w)
            elif kind == 4:
                v2[:, :2] += 0.6 * rng.normal(size=(w, 2))
            else:
                v2[:, 2:4] += 0.15 * rng.normal(size=(w, 2))
            lp2 = logp(s2, v2, y)
            ratio = lp2 - lp
            if kind == 3:
                ratio = ratio + 0.5 * (v2[:, 4:] ** 2 - v[:, 4:] ** 2).sum(1)
            go = np.log(rng.uniform(size=w)) < ratio
            v, s, lp = np.where(go[:, None], v2, v), np.where(go, s2, s), np.where(go, lp2, lp)
            if step >= BURN and step % 20 == 0:
                keep.append(sum(np.exp(prior_m[k][s] + m_sd[k][s] * v[:, 4 + k]) * f2022[k][s] + long2022[k][s] for k in range(2)))
        now = np.array(keep).reshape(len(keep), REPEATS, WALKERS)
        half = [np.median(now[a].transpose(1, 0, 2).reshape(REPEATS, -1), 1) for a in (slice(0, len(keep) // 2), slice(len(keep) // 2, None))]
        out[case] = summary(now.transpose(1, 0, 2).reshape(REPEATS, -1), y_all[:, at].sum(-1)) | {"half_diff": float(np.abs(half[0] - half[1]).max())}
        print(i, t["kind"], case, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in out[case].items()}, flush=True)
    path.write_text(json.dumps(out))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    panel = jm.load()
    for a in sys.argv[2:]:
        {"full": full, "quick": quick}[sys.argv[1]](int(a), panel)
