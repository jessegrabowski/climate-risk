"""Part 2 evaluation (10 Dec), rules fixed before any fit (task note, Part 2):
(i)  5-fold by district: log score per pixel-event of the hierarchy with the field minus the same hierarchy without it, on held-out districts, pooled gain > 2 standard errors
     (SE by district bootstrap) AND no country worse by more than 2 SE.
(ii) gap districts (no footprint): change of predicted flood rate with the field vs without; reported, no pass rule.
(iv) map gate with and without the field (map_gate.gate, same thresholds); reported, no rule.
(v)  convergence of the full-data field fit: r-hat < 1.01 and no divergences on the field parameters; else "not converged, no result".
(iii) (Algeria map) is a separate script. Usage: pixi run python -I experiments/gp_part2/part2_eval.py. Output: results/2026-12-10-gp-district-field/part2/part2_*.csv
"""

import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "experiments/gp_part2")
sys.path.insert(0, "experiments/fine_flood")
import flood_chance_rule as fcr
import hier_fit as hf
import map_gate as mg

R = hf.RES
RNG = np.random.default_rng(20261210)


def boot(diff: np.ndarray, n: np.ndarray, reps=1000):
    """Gain per pixel-event = sum(diff)/sum(n); SE and 89% interval by bootstrap over districts."""
    g = diff.sum() / n.sum()
    idx = RNG.integers(0, len(diff), (reps, len(diff)))
    b = diff[idx].sum(1) / n[idx].sum(1)
    return g, float(b.std(ddof=1)), float(np.quantile(b, 0.055)), float(np.quantile(b, 0.945))


def load_folds(variant: str) -> pd.DataFrame:
    def one(f):  # the 1000+1000 rerun (plain name) wins over the 500+500 fit (_d500), see the guard in part2_plan.md
        for name in (f"{variant}_fold{f}", f"{variant}_fold{f}_d500"):
            if (R / f"{name}_heldout.csv").exists():
                return pd.read_csv(R / f"{name}_heldout.csv").assign(fold=f)
        raise FileNotFoundError(f"{variant} fold {f}")

    return pd.concat([one(f) for f in range(hf.FOLDS)])


def test_i(z) -> pd.DataFrame:
    a, b = load_folds("field").set_index("row"), load_folds("nofield").set_index("row")
    d = a.join(b[["score_model", "score_base"]], rsuffix="_nf")
    d["diff"] = d.score_model - d.score_model_nf
    d = d[d.pixel_events > 0]
    rows = []
    for scope, g in [("ALL", d), *list(d.groupby("country"))]:
        gain, se, lo, hi = boot(g["diff"].to_numpy(), g.pixel_events.to_numpy())
        rows.append(dict(scope=scope, districts=len(g), gain=gain, se=se, ratio=gain / se if se > 0 else np.nan, lo89=lo, hi89=hi))
    out = pd.DataFrame(rows)
    out["worse_than_2se"] = out.gain < -2 * out.se
    out.to_csv(R / "part2_test_i.csv", index=False)
    return out


def full_draws(z, variant: str, ndraw=200):
    post = xr.open_dataset(hf.POST / f"{variant}_posterior.nc")
    field = variant == "field"
    parts = hf.build_model(z, field, z["has"])[1] if field else {}
    return hf.intercept_draws(z, post, parts, field, ndraw)


def qbar(z, a, s, lam):
    """Per district mean over the unit's HAND bins of the annual flood chance 1-exp(-lam q); a: (n, draws), s: (U, 11, draws)."""
    sh = np.stack([z["Lb"][u].astype("float64") @ s[u] for u in range(len(s))])  # (U, 40, draws)
    out = np.empty(a.shape)
    for u in range(len(s)):
        m = z["unit"] == u
        eta = a[m][:, None, :] - sh[u][None, :, :]
        out[m] = (1 - np.exp(-lam[u] / (1 + np.exp(-eta)))).mean(1)
    return out


def test_ii(z, draws) -> pd.DataFrame:
    lam = z["unit_events"] / 19.0
    qf, qn = qbar(z, draws["field"][0], draws["field"][2], lam), qbar(z, draws["nofield"][0], draws["nofield"][2], lam)
    gap = ~z["has"] & (z["unit_events"][z["unit"]] > 0)
    rows = []
    for k, c in enumerate(z["countries"]):
        m = gap & (z["cidx"] == k)
        if not m.any():
            continue
        pf, pn = np.median(qf[m], 1), np.median(qn[m], 1)
        ratio = pf / np.maximum(pn, 1e-9)
        rows.append(dict(country=c, gap_districts=int(m.sum()), median_p_nofield=float(np.median(pn)), median_p_field=float(np.median(pf)),
                         median_ratio=float(np.median(ratio)), p10_ratio=float(np.quantile(ratio, 0.1)), p90_ratio=float(np.quantile(ratio, 0.9)),
                         share_changed_over_25pct=float(np.mean(np.abs(ratio - 1) > 0.25)),
                         median_width89_nofield=float(np.median(np.quantile(qn[m], 0.945, 1) - np.quantile(qn[m], 0.055, 1))),
                         median_width89_field=float(np.median(np.quantile(qf[m], 0.945, 1) - np.quantile(qf[m], 0.055, 1)))))
    out = pd.DataFrame(rows)
    out.to_csv(R / "part2_test_ii.csv", index=False)
    return out


def top_ratio(z, draws_v, u) -> float:
    a = np.median(draws_v[0], 1)
    s = np.median(draws_v[2], 2)
    m = (z["unit"] == u) & z["has"]
    eta = a[m][:, None] - (z["Lb"][u].astype("float64") @ s[u])[None, :]
    q = 1 / (1 + np.exp(-eta))
    N, K = z["obs"][m].ravel(), z["flo"][m].ravel()
    qf = q.ravel()
    o = np.argsort(qf)
    cum = np.cumsum(N[o]) / N.sum()
    top = o[np.minimum((cum * 10).astype(int), 9) == 9]
    return float((qf[top] * N[top]).sum() / max(K[top].sum(), 1e-9))


def test_iv(z, draws) -> pd.DataFrame:
    units = {}
    for variant in ("nofield", "field"):
        f = load_folds(variant)
        for u, name in enumerate(z["unit_names"]):
            rows = [r for r in f.itertuples() if z["unit"][r.row] == u and r.pixel_events > 0]
            if len(rows) < 5:
                lo = np.nan
            else:
                diff = np.array([r.score_model - r.score_base for r in rows])
                lo = boot(diff, np.array([r.pixel_events for r in rows]), 500)[2]
            units[(variant, name)] = lo
    rows = []
    for u, name in enumerate(z["unit_names"]):
        events = int(z["unit_events"][u])
        ndist = int((z["unit"] == u).sum())
        r = dict(unit=name, country=name.split("_")[0], events=events)
        if events == 0:
            rows.append(r | dict(population=np.nan, verdict_nofield="fail", code_nofield="NO_FOOTPRINTS", verdict_field="fail", code_field="NO_FOOTPRINTS"))
            continue
        e = np.load(fcr.OUT / f"pixel_exposure_{name.lower()}.npz")
        pop = np.bincount(e["district"].ravel().astype(int), weights=e["population"].ravel().astype("float64"), minlength=z["local"].max() + 2)
        mine = np.flatnonzero(z["unit"] == u)
        dpop = pop[z["local"][mine]]
        extra = fcr.extra_people(name, float(dpop.sum()))
        tot = dpop.sum() + extra
        has = z["has"][mine]
        r["population"] = float(tot)
        for variant in ("nofield", "field"):
            lo = units[(variant, name)]
            cv_ok = bool(lo > 0) if lo == lo else False
            filled = float(dpop[~has].sum() / tot) if cv_ok else 0.0
            nodata = float((dpop[~has].sum() * (not cv_ok) + extra) / tot)
            ev = mg.Evidence(events, ndist, top_ratio(z, draws[variant], u), lo, filled, nodata)
            ok, code, codes = mg.gate(ev)
            r |= {f"verdict_{variant}": "pass" if ok else "fail", f"code_{variant}": code, f"cv_lo89_{variant}": lo, f"top_ratio_{variant}": ev.top_ratio,
                  f"reasons_{variant}": "; ".join(codes) or "OK"}
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(R / "part2_test_iv_units.csv", index=False)
    ctry = []
    for iso, us in fcr.COUNTRIES.items():
        sub = out[out.unit.isin(us)]
        big = sub[sub.population.fillna(1e18) >= fcr.MIN_POP_SHARE * sub.population.fillna(0).sum()] if sub.population.notna().any() else sub
        row = dict(country=iso)
        for v in ("nofield", "field"):
            row[f"verdict_{v}"] = "pass" if (big[f"verdict_{v}"] == "pass").all() else "fail"
            row[f"why_{v}"] = "OK" if row[f"verdict_{v}"] == "pass" else "; ".join(f"{u}: {c}" for u, c in zip(big.unit[big[f"verdict_{v}"] == "fail"], big[f"code_{v}"][big[f"verdict_{v}"] == "fail"]))
        ctry.append(row)
    ctry = pd.DataFrame(ctry)
    ctry.to_csv(R / "part2_test_iv_countries.csv", index=False)
    return ctry


def test_v() -> dict:
    j = json.loads((R / "field.json").read_text())
    ok = j.get("field_max_r_hat", 9) < 1.01 and j.get("divergences") == 0
    res = dict(field_max_r_hat=j.get("field_max_r_hat"), divergences=j.get("divergences"), min_ess_field=j.get("field_min_ess_bulk"), converged=bool(ok))
    (R / "part2_test_v.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    z = hf.load()
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("(v)", test_v())
    print("(i)\n", test_i(z).round(4).to_string(index=False))
    draws = {v: full_draws(z, v) for v in ("nofield", "field")}
    print("(ii)\n", test_ii(z, draws).round(3).to_string(index=False))
    print("(iv)\n", test_iv(z, draws).to_string(index=False))


if __name__ == "__main__":
    main()
