"""Place precision of floods and the technological placebo under three ways of placing events (16 Dec 2026, coordinator; for Jan's placebo decision).

SEA, 2000 to the latest year. Placebo = k3.EVENT_SET["DRY"] (technological, without water transport and spills). Ways of placing:
  current : EM-DAT admin units + Geo-Disasters (what prep_records / build_record use now)
  text    : EM-DAT's written Location text only, read with the library's resolve_location_text (GADM gazetteer, cached GeoNames; offline)
For each class and way: events placed below country level, their level (ADM1 if any province is named, else ADM2, as build_record does) and how many of
the 4,400 districts each named place covers (median, and median share of its country). Counts only, no record content.
Run: pixi run python -u -I experiments/joint_flood/text_place_check.py 27
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "experiments/spatial_hazard")
sys.path.insert(0, "experiments/gp_part2")
import district_field_k3 as k3
import numpy as np
import polars as pl
import space_time as st

from climate_risk.config.registry import load_place, resolve_isos
from climate_risk.data.geo_disasters import load_resolved_units
from climate_risk.data.placement import resolve_location_text
from climate_risk.data_functions.emdat_processing import event_geography, load_emdat_events

isos = sorted(resolve_isos(load_place("sea")))
geo = st.build_geography(tuple(isos))
atoms, index = geo["atoms"], geo["unit_index"]
a_iso = atoms["iso"].to_numpy()
atoms_of_adm1 = {gid: np.flatnonzero(atoms["parent"].to_numpy() == gid) for gid in geo["adm1"]["gid"]}
ev = load_emdat_events(st.CACHE).filter(pl.col("ISO").is_in(isos) & (pl.col("date").dt.year() >= 2000))
resolved = pl.from_pandas(load_resolved_units(isos, st.CACHE)).select("DisNo.", "gid", "name", pl.col("admin_level").cast(pl.Int8), pl.col("geocoding_q").cast(pl.Int8), "overlap")
uncoded = [c for c in ("Admin Units", "GADM Admin Units") if c in ev.columns]


def places(events, geography):
    """Per event: level and number of districts named, as in k3.build_record (ADM0 = country only)."""
    out = []
    for (disno,), rows in geography.group_by("DisNo.", maintain_order=True):
        iso = events.filter(pl.col("DisNo.") == disno)["ISO"][0]
        named = {}
        for admin, gid in rows.filter(pl.col("gid").is_not_null()).select("admin_level", "gid").iter_rows():
            if admin in st.LEVEL_OF_ADMIN and gid in index[st.LEVEL_OF_ADMIN[admin]].index:
                named.setdefault(st.LEVEL_OF_ADMIN[admin], []).append(gid)
        if "ADM1" in named:
            found = np.unique(np.concatenate([atoms_of_adm1[x] for x in named["ADM1"]] + [index["ADM2"].loc[named.get("ADM2", [])].to_numpy()]))
            level = "ADM1"
        elif "ADM2" in named:
            found, level = np.unique(index["ADM2"].loc[named["ADM2"]].to_numpy()), "ADM2"
        else:
            found, level = np.flatnonzero(a_iso == iso), "ADM0"
        n_c = int((a_iso == iso).sum())
        out.append(dict(iso=iso, level=level, n=len(found), share=len(found) / n_c))
    return pl.DataFrame(out)


def summary(df):
    sub = df.filter(pl.col("level") != "ADM0")
    return dict(events=df.height, placed=sub.height, adm1=int((sub["level"] == "ADM1").sum()), adm2=int((sub["level"] == "ADM2").sum()),
                median_districts=float(sub["n"].median()) if sub.height else None, median_share=float(sub["share"].median()) if sub.height else None,
                placed_by_country={k: int(v) for k, v in sub.group_by("iso").len().sort("iso").iter_rows()})


res = {}
for label, name in (("K3", "flood"), ("DRY", "placebo")):
    e = ev.filter(k3.EVENT_SET[label])
    res[f"{name}_current"] = summary(places(e, event_geography(e, resolved=resolved)))
    forced = e.with_columns([pl.lit(None).cast(e.schema[c]).alias(c) for c in uncoded])  # read every event's text, also where EM-DAT coded units
    ft, tr = resolve_location_text(forced, st.CACHE)
    res[f"{name}_text"] = summary(places(e, event_geography(forced, from_text=ft, text_resolution=tr)))
    res[f"{name}_text"]["names_written"], res[f"{name}_text"]["names_reached"] = int(tr["names_written"].sum()), int(tr["names_reached"].sum())
    for k in (f"{name}_current", f"{name}_text"):
        print(k, json.dumps(res[k]), flush=True)
Path("results/2026-12-13-joint-flood/sim/fit_check_27_place.json").write_text(json.dumps(res, indent=1))
