"""Part 2 prep (10 Dec): assemble the cached district x HAND-bin tables of all fitted units into one set of arrays for the hierarchy fit.
Units and table files as used by the current layer (SEA units with the automatic split, tag _auto; North Africa and Iberia with the Global Surface Water mask when a mask file exists),
plus the zero-footprint units (LBY_E, LBY_W, TLS), whose districts have no likelihood and so get the field prior. Districts without pixels in the unit are dropped.
District centroids (lon, lat) are the mean of the unit's usable pixel centres. Output: data/processed/gp_part2/units.npz (no raw data redistributed; derived, untracked).
Usage: pixi run python -I experiments/gp_part2/prep_units.py
"""

import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, "experiments/fine_flood")
import abs_prob_v2 as v2
import common as c

OUT = Path("data/processed/fine_flood")
UNITS = {  # unit -> (country, table stem)
    "LAO": ("LAO", "lao"), "KHM": ("KHM", "khm"), "VNM": ("VNM", "vnm"), "THA": ("THA", "tha"), "MMR": ("MMR", "mmr"),
    "MYS_U0": ("MYS", "mys_u0"), "MYS_U1": ("MYS", "mys_u1"), "PHL_U0": ("PHL", "phl_u0"), "PHL_U1": ("PHL", "phl_u1"),
    "IDN_U0": ("IDN", "idn_u0"), "IDN_U1": ("IDN", "idn_u1"), "IDN_U2": ("IDN", "idn_u2"), "IDN_U3": ("IDN", "idn_u3"),
    "TUN": ("TUN", "tun"), "MAR": ("MAR", "mar"), "ESP_MAIN": ("ESP", "esp_main"), "PRT_MAIN": ("PRT", "prt_main"), "EGY": ("EGY", "egy"),
    "DZA_W": ("DZA", "dza_w"), "DZA_E": ("DZA", "dza_e"), "SDN_N": ("SDN", "sdn_n"), "SDN_S": ("SDN", "sdn_s"),
    "LBY_E": ("LBY", "lby_e"), "LBY_W": ("LBY", "lby_w"), "TLS": ("TLS", "tls"),
}
B, KNOT_Q = v2.B, v2.KNOT_Q


def table_file(stem: str) -> dict:
    gsw = OUT / f"abs2_tables_{stem}_gsw.npz"
    return dict(np.load(gsw if gsw.exists() else OUT / f"abs2_tables_{stem}.npz"))


def centroids(stem: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.load(OUT / f"pixel_index_{stem}.npz")
    district = idx["district"].astype(np.int64)
    ox, oy = (float(v) for v in idx["origin"])
    usable = np.isfinite(idx["index"]) & (district > 0)
    sx, sy, cnt = np.zeros(n), np.zeros(n), np.zeros(n)
    for r0 in range(0, district.shape[0], 500):
        d, u = district[r0 : r0 + 500], usable[r0 : r0 + 500]
        rows, cols = np.nonzero(u)
        dd = d[rows, cols]
        sx += np.bincount(dd, weights=ox + (cols + 0.5) * c.STEP, minlength=n)[:n]
        sy += np.bincount(dd, weights=oy - (rows + r0 + 0.5) * c.STEP, minlength=n)[:n]
        cnt += np.bincount(dd, minlength=n)[:n]
    return sx / np.maximum(cnt, 1), sy / np.maximum(cnt, 1)


def main() -> None:
    rows = {k: [] for k in ("unit", "country", "local", "obs", "flo", "has", "feats", "lon", "lat", "n_obs")}
    Lb, info = [], []
    for u, (country, stem) in UNITS.items():
        t = table_file(stem)
        n = t["obs"].shape[0]
        lon, lat = centroids(stem, n)
        keep = np.flatnonzero((t["use_d"] > 0) & (np.arange(n) >= 1))
        mids = t["xb"]
        knots = np.interp(KNOT_Q, (np.arange(B) + 0.5) / B, mids)
        Lb.append(v2.seg_matrix(mids, knots))
        rows["unit"] += [len(Lb) - 1] * len(keep)
        rows["country"] += [country] * len(keep)
        rows["local"] += keep.tolist()
        rows["obs"].append(t["obs"][keep])
        rows["flo"].append(t["flo"][keep])
        rows["n_obs"] += t["n_obs"][keep].tolist()
        rows["has"] += (t["n_obs"][keep] >= 1).tolist()
        rows["feats"].append(t["feats"][keep])
        rows["lon"] += lon[keep].tolist()
        rows["lat"] += lat[keep].tolist()
        info.append((u, country, stem, int(t["n_events"]), len(keep), int((t["n_obs"][keep] >= 1).sum())))
        print(info[-1], flush=True)
    np.savez_compressed(
        "data/processed/gp_part2/units.npz",
        unit=np.array(rows["unit"]), country=np.array(rows["country"]), local=np.array(rows["local"]),
        obs=np.vstack(rows["obs"]).astype("float32"), flo=np.vstack(rows["flo"]).astype("float32"),
        has=np.array(rows["has"]), n_obs=np.array(rows["n_obs"]), feats=np.vstack(rows["feats"]),
        lon=np.array(rows["lon"]), lat=np.array(rows["lat"]), Lb=np.stack(Lb),
        unit_names=np.array(list(UNITS)), unit_events=np.array([i[3] for i in info]),
    )
    print("districts", len(rows["unit"]), "with data", int(np.sum(rows["has"])))


if __name__ == "__main__":
    main()
