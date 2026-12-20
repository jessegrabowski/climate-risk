"""
v10 check (coordinator, 17 Dec): do area and yield share their country responders, as v10 assumes? Saved draws only.

For each outcome k, country c and posterior draw, take v10's residuals e (outcome minus everything v10 fits, as in ``loglik``) in the
country's dry years for that outcome (its own hazard <= -1.5: sowing SPEI-3 for area, growing-season SPEI for yield) and the fitted
drought response there, g = m[c] * f_k(x). If the country's true multiplier for outcome k differs from the shared one, the residuals
line up with g: the least-squares extra multiplier is delta = sum(e g / s^2) / sum(g^2 / s^2), and its scaled form
z = sum(e g / s^2) / sqrt(sum(g^2 / s^2)) is about standard noise when v10 is right.
    T_k = mean over countries of z^2 (countries with at least 2 dry years);
    D_k = mean dry-year residual (in units of sigma) of the strong responders (top 10% of v10's multiplier): negative if v10 gives
          them too little loss in outcome k.
Each is compared with the same statistic on replicated noise (bivariate t with the draw's nu, rho, sigma), so p_T = P(T_rep >= T_obs)
and p_D = P(D_rep <= D_obs). Small p_T: the outcome needs its own country multipliers.
Calibration: the misspecified sets (sim_v8_shared_separate) against the same sets with the matching truth (sim_v8_shared).
Usage: ``pixi run python -I experiments/drought_structure/ppc_split.py calibrate`` or ``... real [store]`` (default fits_shared/main)
"""

import importlib.util
import os
import sys

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "results" / "2026-12-13-drought-structure"
DRAWS = 300
CUT = -1.5


def _load(name: str, path: Path, env: dict):
    os.environ.update(env)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def check(jm, p: dict, data: dict, y: np.ndarray, rng: np.random.Generator, label: str, extra: list[str] | None = None) -> dict:
    n = len(p["nu"])
    pick = np.linspace(0, n - 1, min(DRAWS, n)).astype(int)
    q = {k: v[pick] for k, v in p.items() if np.ndim(v) and len(v) == n}
    idx, x, nc = data["idx"], data["x"], len(data["iso"])
    now, lag = jm.effects(q, x, idx, data["cov"])
    s = np.stack([q[f"sigma_{k}"][:, idx] for k in jm.KINDS], -1)
    mu = np.stack([q[f"a_{k}"][:, idx] + q[f"year_{k}"][:, data["yidx"]] for k in jm.KINDS], -1)
    e = y[None] - mu - now + q["kappa"][:, None, None] * lag  # draws, rows, outcome
    m = len(pick)
    nu, rho = q["nu"][:, None], q["rho"][:, None]
    zz = rng.standard_normal((m, len(idx), 2))
    zz[..., 1] = rho * zz[..., 0] + np.sqrt(1 - rho**2) * zz[..., 1]
    rep = s * zz / np.sqrt(rng.chisquare(nu, (m, len(idx))) / nu)[..., None]
    strong = np.median(q["mult_area"], 0) >= np.quantile(np.median(q["mult_area"], 0), 0.9)
    out = {"label": label}
    for k, o in enumerate(jm.KINDS):
        g = q[f"mult_{o}"][:, idx] * (q[f"coef_{o}"] @ jm.basis(x[:, 0, k]).T)
        dry = x[:, 0, k] <= CUT
        cnt = np.bincount(idx[dry], minlength=nc)
        ok = cnt >= 2
        res = {}
        for name, ee in (("obs", e[..., k]), ("rep", rep[..., k])):
            w = np.where(dry[None], 1.0, 0.0) / s[..., k] ** 2
            num = np.stack([np.bincount(idx, weights=(ee * g * w)[d], minlength=nc) for d in range(m)])
            den = np.stack([np.bincount(idx, weights=(g * g * w)[d], minlength=nc) for d in range(m)])
            good = ok[None] & (den > 0)
            z = np.where(good, num / np.sqrt(np.where(den > 0, den, 1)), 0.0)
            t_stat = (z**2).sum(1) / np.maximum(good.sum(1), 1)
            r = np.where(dry[None], ee / s[..., k], 0.0)
            sr = np.stack([np.bincount(idx, weights=r[d], minlength=nc) for d in range(m)])
            sel = ok & strong
            d_stat = (sr[:, sel] / cnt[sel]).mean(1) if sel.any() else np.zeros(m)
            zg = np.where(good, z, np.nan)
            t_med = np.nanmedian(zg**2, axis=1)  # v2: robust to the t errors' heavy tails
            t_trim = np.nanmean(np.clip(zg, -3, 3) ** 2, axis=1)  # v2: z clipped at +-3
            mean_r = np.where(ok[None], sr / np.maximum(cnt, 1)[None], np.nan)
            spread = np.nanmean(np.abs(mean_r - np.nanmedian(mean_r, axis=1, keepdims=True)), axis=1)  # v2: spread of dry-year means
            res[name] = (t_stat, d_stat, z, t_med, t_trim, spread)
        (t_o, d_o, z_o, *v2o), (t_r, d_r, _, *v2r) = res["obs"], res["rep"]
        v2 = {lab: (float((b >= a).mean()), float(np.median(a)), float(np.median(b))) for lab, a, b in zip(("T_med", "T_trim", "spread"), v2o, v2r, strict=True)}
        out[o] = {
            "countries": int(ok.sum()), "T_obs": float(np.median(t_o)), "T_rep": float(np.median(t_r)), "p_T": float((t_r >= t_o).mean()),
            "D_obs": float(np.median(d_o)), "D_rep": float(np.median(d_r)), "p_D": float((d_r <= d_o).mean()),
        }  # fmt: skip
        line = (f"{label:34s} {o:5s}: countries {ok.sum():3d}; T obs {np.median(t_o):5.2f} rep {np.median(t_r):5.2f}, p_T {out[o]['p_T']:.3f}; "
                f"strong countries' dry-year residual D obs {np.median(d_o):+.3f} rep {np.median(d_r):+.3f}, p_D {out[o]['p_D']:.3f}; "
                + "; ".join(f"p_{lab} {pv:.3f} ({a:.2f} vs {b:.2f})" for lab, (pv, a, b) in v2.items()))
        out[o] |= {f"p_{lab}": pv for lab, (pv, _, _) in v2.items()}
        for iso in extra or []:
            c = list(data["iso"]).index(iso)
            line += f"; {iso} z {np.median(z_o[:, c]):+.2f} (dry years {cnt[c]})"
        print(line)
    sys.stdout.flush()
    return out


def calibrate() -> None:
    sets = [7, 15, 8, 10]
    for mode, store in (("separate", "sim_v8_shared_separate"), ("", "sim_v8_shared")):
        sim = _load(f"sim_{mode or 'shared'}", HERE / "simulate.py", {"DROUGHT_SAMPLER": "shared", "DROUGHT_TRUTH": mode})
        data = sim.jm.load()
        for i in sets:
            f = R / store / f"draws_{i:02d}.npz"
            if not f.exists():
                continue
            rng = np.random.default_rng(1300 + i)
            t = sim.truth(i, rng)
            y, _, _ = sim.make(t, data, rng)
            p = {k: v.astype(float) for k, v in np.load(f).items() if v.dtype.kind == "f"}
            check(sim.jm, p, data, y, np.random.default_rng(5), f"set {i:2d} ({t['kind']}), truth {'separate' if mode else 'shared'}")


def real(store: str) -> None:
    jm = _load("joint_model_shared", HERE / "joint_model_shared.py", {})
    data = jm.load()
    p = {k: v.astype(float) for k, v in np.load(R / f"{store}.npz").items() if v.dtype.kind == "f"}
    check(jm, p, data, data["y"], np.random.default_rng(5), f"real {store}", extra=["MAR"])


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate()
    else:
        real(sys.argv[2] if len(sys.argv) > 2 else "fits_shared/main")
