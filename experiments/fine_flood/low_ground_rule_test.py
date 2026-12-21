"""
Does the Laos low-ground rule describe where satellite floods lie in other countries? Plan and pass marks: results/2026-12-21-global-rule-tests/plan.md.

``tables <unit>`` counts observed and flooded pixels and people per flood x district x height bin; ``score`` reads all tables and writes low_ground.csv.
Usage: ``pixi run python -I experiments/fine_flood/low_ground_rule_test.py tables MAR`` then ``... score``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abs_prob_v2 as a
import absolute_probability_country as apc
import common as c

RES = Path("results/2026-12-21-global-rule-tests")
COUNTRIES = {
    "MAR": ["MAR"], "ESP": ["ESP_MAIN"], "EGY": ["EGY"], "SDN": ["SDN_N", "SDN_S"],
    "LAO": ["LAO"], "KHM": ["KHM"], "VNM": ["VNM"], "THA": ["THA"],
    "TUN": ["TUN"], "DZA": ["DZA_W", "DZA_E"], "PRT": ["PRT_MAIN"],
    "IND": ["IND_U0", "IND_U1", "IND_U2", "IND_U3"], "PAK": ["PAK"], "TCD": ["TCD"], "BFA": ["BFA"], "BDI": ["BDI"],
}  # fmt: skip
EDGES = np.concatenate([[-1.0], np.linspace(0.05, 7.0, 70), [1e9]])  # log(1 + height), fixed bins for every country
BETA, MEAN, SD = -1.246163277855027, apc.HAND_MEAN, apc.HAND_SD
MIN_CELLS, DRAWS, SEED = 50, 4000, 20261221


def tables(unit: str) -> None:
    district, usable, x, ter, ox, oy = a.grids(unit)
    suffix = "_gsw" if (a.OUT / f"abs2_tables_{unit.lower()}_gsw.npz").exists() else ""
    use = np.load(a.OUT / f"abs2_tables_{unit.lower()}{suffix}.npz")["use"].astype(bool) & usable
    people = np.load(a.OUT / f"pixel_exposure_{unit.lower()}.npz")
    key = next(k for k in people.files if people[k].shape == district.shape and k != "district")
    people = np.nan_to_num(people[key]).astype("float64")
    flat = np.nan_to_num(ter["slope_deg"], nan=90.0) < 5
    nb = len(EDGES) - 1
    bin_id = (np.searchsorted(EDGES, np.nan_to_num(x), side="right") - 1).clip(0, nb - 1)
    cell = district.astype(np.int64) * nb + bin_id
    size = (int(district.max()) + 1) * nb
    out = {k: [] for k in ("event", "cell", "obs", "flo", "obs_p", "flo_p", "obs_f", "flo_f")}
    for event in c.gfd_events():
        band = apc.read_event(event["paths"], ox, oy, district.shape)
        if band is None:
            continue
        observed = np.isfinite(band["flooded"]) & (band["clear_views"] > 0) & (band["jrc_perm_water"] != 1) & use
        hit = observed & (band["flooded"] > 0)
        if hit.sum() < MIN_CELLS:
            continue
        obs = np.bincount(cell[observed], minlength=size)
        full = {
            "obs": obs,
            "flo": np.bincount(cell[hit], minlength=size),
            "obs_p": np.bincount(cell[observed], weights=people[observed], minlength=size),
            "flo_p": np.bincount(cell[hit], weights=people[hit], minlength=size),
            "obs_f": np.bincount(cell[observed & flat], minlength=size),
            "flo_f": np.bincount(cell[hit & flat], minlength=size),
        }
        keep = np.flatnonzero(obs)
        out["event"].append(np.full(len(keep), int(event["dfo"])))
        out["cell"].append(keep)
        for k, v in full.items():
            out[k].append(v[keep])
    xb = np.bincount(bin_id[use], weights=x[use].astype("float64"), minlength=nb) / np.maximum(np.bincount(bin_id[use], minlength=nb), 1)  # fmt: skip
    np.savez_compressed(a.OUT / f"low_ground_{unit.lower()}.npz", xb=xb, people_key=key, **{k: np.concatenate(v) for k, v in out.items()})  # fmt: skip
    print(unit, "floods", len(out["event"]), "people layer", key, "people", round(people[district > 0].sum()), flush=True)  # fmt: skip


def load(units, o, f):
    """Per flood: district x bin arrays (observed, flooded, bin mean of x) for districts with enough flooded and dry pixels."""
    floods = {}
    for unit in units:
        z = np.load(a.OUT / f"low_ground_{unit.lower()}.npz")
        nb = len(z["xb"])
        for e in np.unique(z["event"]):
            m = z["event"] == e
            d, b = np.divmod(z["cell"][m], nb)
            ids, row = np.unique(d, return_inverse=True)
            grid = {}
            for k in ("obs", "flo", o, f):
                grid[k] = np.zeros((len(ids), nb))
                grid[k][row, b] = z[k][m]
            ok = (grid["flo"].sum(1) >= MIN_CELLS) & ((grid["obs"] - grid["flo"]).sum(1) >= MIN_CELLS)
            ok &= (grid[f].sum(1) > 0) & (grid[o].sum(1) > grid[f].sum(1))
            if ok.any():
                floods.setdefault(e, []).append((grid[o][ok], grid[f][ok], z["xb"]))
    return floods


def gain(parts, beta):
    """Log score per flooded unit (pixel or person), rule against alike, over one flood."""
    top = bottom = 0.0
    for obs, flo, xb in parts:
        logw = beta * (xb - MEAN) / SD
        w = np.exp(logw)
        share = np.log(obs.sum(1)) - np.log((obs * w).sum(1))
        top += (flo * logw).sum() + (flo.sum(1) * share).sum()
        bottom += flo.sum()
    return top / bottom


def auc(parts):
    top = bottom = 0.0
    for obs, flo, _ in parts:
        dry = obs - flo
        higher = dry.sum(1, keepdims=True) - np.cumsum(dry, 1)
        value = (flo * (higher + 0.5 * dry)).sum(1) / (flo.sum(1) * dry.sum(1))
        top += (value * flo.sum(1)).sum()
        bottom += flo.sum()
    return top / bottom


def interval(v, rng):
    v = np.asarray(v)
    boot = v[rng.integers(0, len(v), (DRAWS, len(v)))].mean(1)
    return v.mean(), *np.quantile(boot, [0.055, 0.945])


def score() -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    for iso, units in COUNTRIES.items():
        row = {"iso": iso}
        for name, o, f in (("pixel", "obs", "flo"), ("people", "obs_p", "flo_p"), ("flat", "obs_f", "flo_f")):
            floods = list(load(units, o, f).values())
            row[f"{name}_floods"] = len(floods)
            g = [gain(p, BETA) for p in floods]
            row[f"{name}_gain"], row[f"{name}_lo"], row[f"{name}_hi"] = interval(g, rng)
            row[f"{name}_positive"] = int((np.array(g) > 0).sum())
            row[f"{name}_auc"], row[f"{name}_auc_lo"], row[f"{name}_auc_hi"] = interval([auc(p) for p in floods], rng)

            def best(sample):
                return minimize_scalar(lambda b: -np.mean([gain(p, b) for p in sample]), bounds=(-8, 4), method="bounded").x  # fmt: skip

            row[f"{name}_slope"] = best(floods)
            draws = [best([floods[i] for i in rng.integers(0, len(floods), len(floods))]) for _ in range(200)]
            row[f"{name}_slope_lo"], row[f"{name}_slope_hi"] = np.quantile(draws, [0.055, 0.945])
        row["verdict"] = (
            "HOLDS" if row["pixel_lo"] > 0 and row["people_lo"] > 0 else "FAILS" if row["people_hi"] < 0 else "UNCLEAR"
        )
        rows.append(row)
    table = pl.DataFrame(rows)
    table.write_csv(RES / "low_ground.csv")
    for name in ("pixel", "people", "flat"):
        print(name)
        for r in rows:
            print("  {iso} n={0:>3} pos={1:>3} gain {2:+.2f} ({3:+.2f} to {4:+.2f})  rank {5:.2f} ({6:.2f}-{7:.2f})  slope {8:.2f} ({9:.2f} to {10:.2f})".format(*[r[f"{name}_{k}"] for k in ("floods", "positive", "gain", "lo", "hi", "auc", "auc_lo", "auc_hi", "slope", "slope_lo", "slope_hi")], iso=r["iso"]))  # fmt: skip
    print({r["iso"]: r["verdict"] for r in rows})


if __name__ == "__main__":
    tables(sys.argv[2]) if sys.argv[1] == "tables" else score()
