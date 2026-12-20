"""Step 3 input: the REAL flood records, laid out exactly like the simulated ones. Refuses to run until the Step 2 report is in cc-status.md.

EM-DAT floods and dry technological events (no water transport, no spills), 2000 to the latest year: one entry per event, the districts it names (an event naming
only the country is kept in the yearly counts but says nothing on where). Satellite: flooded pixel-views per district and event, and per height bin.
DesInventar: Vietnamese flood records per province, 2000-2019, matched to today's provinces by name (Ha Tay joined Ha Noi in 2008).
Usage: pixi run python -I experiments/joint_flood/prep_records.py      Output: data/processed/joint_flood/records_sea.pkl
"""

import pickle
import sys
import unicodedata

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, "experiments/spatial_hazard")
sys.path.insert(0, "experiments/gp_part2")
import district_field_k3 as k3
import prep_units as pu
import space_time as st

from climate_risk.config.registry import load_place, resolve_isos
from climate_risk.data_functions.emdat_processing import load_emdat_events

STATUS = Path("/mnt/c/Users/Jan/Documents/Claude/PGR/cc-status.md")
OUT = Path("data/processed/joint_flood")
FIRST = 2000


def plain(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("Đ", "D").replace("đ", "d"))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn").lower()
    for w in ("thanh pho", "tp", "city"):
        s = s.replace(w, "")
    return "".join(ch for ch in s if ch.isalpha())


ALIAS = {"hatay": "hanoi", "daclac": "daklak", "dacnong": "daknong"}


def main() -> None:
    if "Step 2 REPORT" not in STATUS.read_text():
        sys.exit("The Step 2 report is not in cc-status.md yet: no real flood record may be read.")
    g = dict(np.load(OUT / "geometry_sea.npz"))
    isos, c = np.unique(g["iso"], return_inverse=True)
    geo = st.build_geography(tuple(resolve_isos(load_place("sea"))))
    assert (geo["atoms"]["gid"].to_numpy(str) == g["gid"]).all()
    ev = load_emdat_events(st.CACHE)
    last = int(ev.filter(pl.col("Disaster Type") == "Flood")["date"].dt.year().max())
    years = np.arange(FIRST, last + 1)
    out = dict(years=years, isos=isos)
    for name, label in (("flood", "K3"), ("tech", "DRY")):
        rec = k3.build_record(geo, k3.EVENT_SET[label], FIRST, last)
        counts = np.zeros((len(isos), len(years)), int)
        named, rc, ids, yrs, level = [], [], [], [], []
        for (lvl, year, _), u, dis in zip(rec["keys"], rec["unions"], rec["ids"], strict=True):
            k = c[u[0]]
            counts[k, year - FIRST] += len(dis)
            if lvl == "ADM0" or len(u) == (c == k).sum():
                continue
            for x in dis:
                named.append(np.asarray(u, int)), rc.append(k), ids.append(x), yrs.append(year), level.append(lvl)
        out[name] = (named, np.array(rc, dtype=int))  # dtype: an empty list (no event naming a place) must still index
        out[f"{name}_meta"] = pd.DataFrame(dict(disno=ids, year=yrs, level=level, iso=isos[np.array(rc, dtype=int)], units=[len(u) for u in named]))
        out[f"{name}_counts"] = counts
        print(name, "events", int(counts.sum()), "naming a place", len(named), "\n", out[f"{name}_meta"].groupby(["iso", "level"]).size().unstack(fill_value=0))
    z = np.load("data/processed/gp_part2/units.npz")
    ok = g["row"] >= 0
    K = np.zeros_like(g["views"])
    K[ok] = z["flo"][g["row"][ok]]
    K_ev = np.full(len(g["ev_d"]), -1.0)
    for u, (_, stem) in enumerate(pu.UNITS.values()):
        j = np.flatnonzero(g["ev_e"] // 1000 == u)
        if len(j):
            f = pu.OUT / f"abs2_tables_{stem}_gsw.npz"
            t = np.load(f if f.exists() else pu.OUT / f"abs2_tables_{stem}.npz")
            K_ev[j] = t["flo_e"].sum(2)[g["ev_e"][j] % 1000, z["local"][g["row"][g["ev_d"][j]]]]
    assert (K_ev >= 0).all() and (K_ev <= g["ev_n"]).all()
    out["K"], out["K_ev"] = K, K_ev
    # DesInventar, Viet Nam
    v = np.flatnonzero(isos == "VNM")[0]
    ids = np.unique(g["adm1"][c == v])
    prov = np.where(c == v, np.searchsorted(ids, g["adm1"]).clip(0, len(ids) - 1), -1)
    names = {plain(n): i for i, n in enumerate(geo["adm1"].set_index("gid").loc[ids, "name"])}
    di = pl.read_csv("results/2026-12-13-joint-flood/di_vnm.csv", infer_schema_length=0).filter(pl.col("evento").is_in(["Lũ", "Lũ quét"]) & (pl.col("fechano").cast(pl.Int32, strict=False) >= FIRST))
    cnt, lost = np.zeros(len(ids), int), {}
    for n in di["name0"].fill_null("").to_list():
        key = ALIAS.get(plain(n), plain(n))
        if key in names:
            cnt[names[key]] += 1
        else:
            lost[n] = lost.get(n, 0) + 1
    print("DesInventar records placed", cnt.sum(), "of", di.height, "| not placed:", lost, "| provinces with none:", int((cnt == 0).sum()))
    lz = np.log(np.bincount(prov[c == v], weights=g["pop"][c == v]))
    out["di"] = dict(prov=prov, logpop_z=(lz - lz.mean()) / lz.std(), counts=cnt)
    # income: log GDP per person, World Bank, deviation from the country's mean over the period
    wb = pl.read_parquet("data/world_bank.parquet")
    print("World Bank columns:", wb.columns)
    ycol = next(x for x in wb.columns if x.lower() in ("year", "start_year") or "date" in x.lower())
    ccol = next(x for x in wb.columns if x.lower() in ("iso", "country_code", "iso3"))
    gcol = "gdp_per_cap_usd" if "gdp_per_cap_usd" in wb.columns else "gdp_per_cap"  # 16 Dec: the cached data/world_bank.parquet has "gdp_per_cap", not "gdp_per_cap_usd" (which indicator it holds is not checked)
    print("income column used:", gcol)
    yy = pl.col(ycol).dt.year() if wb[ycol].dtype.is_temporal() else pl.col(ycol).cast(pl.Int32)
    w = wb.select(pl.col(ccol).alias("iso"), yy.alias("year"), pl.col(gcol).log().alias("v")).to_pandas().pivot_table(index="iso", columns="year", values="v").reindex(index=isos, columns=years)
    w = w.ffill(axis=1).bfill(axis=1)
    out["income"] = np.nan_to_num(w.sub(w.mean(axis=1), axis=0).to_numpy())
    with (OUT / "records_sea.pkl").open("wb") as fh:
        pickle.dump(out, fh)


if __name__ == "__main__":
    main()
