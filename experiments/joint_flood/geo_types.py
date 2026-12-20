"""Side check (16 Dec 2026, coordinator): does Geo-Disasters (Teber et al. 2025, local GeoPackage only) place earthquakes or landslides? Counts only; not the placebo.
Reads the attribute table with sqlite3 (no geometry). Usage (through the scheduler): pixi run python -u -I experiments/joint_flood/geo_types.py 27
"""

import json
import sqlite3
from pathlib import Path

SEA = ("IDN", "KHM", "LAO", "MMR", "MYS", "PHL", "THA", "TLS", "VNM")
con = sqlite3.connect(f"file:{Path('data/geo_disasters/disaster_subnational_90_23.gpkg').resolve()}?mode=ro", uri=True)
layers = [r[0] for r in con.execute("select table_name from gpkg_contents")]
out = dict(layers=layers)
for lay in layers:
    cols = [r[1] for r in con.execute(f'pragma table_info("{lay}")')]
    tcol = next((x for x in cols if x.lower() in ("disastertype", "disaster_type", "type", "disaster")), None)
    icol = next((x for x in cols if x.lower() in ("iso", "iso3")), None)
    idcol = next((x for x in cols if x.lower() in ("disasterno", "disaster_no", "dis_no", "id")), None)
    res = dict(columns=cols, type_column=tcol)
    if tcol:
        ev = f'count(distinct "{idcol}")' if idcol else "count(*)"
        res["all_by_type"] = {str(t): [rows, events] for t, rows, events in con.execute(f'select "{tcol}", count(*), {ev} from "{lay}" group by 1 order by 2 desc')}
        if icol:
            q = ",".join(f"'{x}'" for x in SEA)
            res["sea_by_type_country"] = [list(r) for r in con.execute(f'select "{tcol}", "{icol}", count(*), {ev} from "{lay}" where "{icol}" in ({q}) group by 1, 2 order by 1, 2')]
    out[lay] = res
# 16 Dec: Geo-Disasters carries no type column, only EM-DAT's DisNo.; types come from the local EM-DAT workbook (counts only)
import pandas as pd  # noqa: E402

lay = layers[0]
geo = pd.DataFrame(con.execute(f'select distinct "DisNo.", "ISO", "admin_level" from "{lay}"').fetchall(), columns=["DisNo.", "ISO", "admin_level"])
from climate_risk.data_functions.emdat_processing import load_emdat_events  # noqa: E402

em = load_emdat_events(Path("data")).select("DisNo.", "Disaster Type").to_pandas()
j = geo.merge(em.drop_duplicates("DisNo."), on="DisNo.", how="left")
ev = j.drop_duplicates("DisNo.")
out["events_by_type_all"] = ev["Disaster Type"].fillna("not in EM-DAT file").value_counts().to_dict()
sea = j[j["ISO"].isin(SEA)]
out["sea_events_by_type"] = sea.drop_duplicates("DisNo.")["Disaster Type"].fillna("not in EM-DAT file").value_counts().to_dict()
pick = sea[sea["Disaster Type"].isin(["Earthquake", "Mass movement (wet)", "Mass movement (dry)", "Volcanic activity"])]
out["sea_geophysical_and_landslide_by_country"] = {f"{t} | {i}": int(n) for (t, i), n in pick.drop_duplicates(["DisNo.", "ISO"]).groupby(["Disaster Type", "ISO"]).size().items()}
out["sea_geophysical_and_landslide_admin_levels"] = {str(k): int(v) for k, v in pick["admin_level"].value_counts().items()}
print(json.dumps(out, indent=1), flush=True)
Path("results/2026-12-13-joint-flood/real").mkdir(parents=True, exist_ok=True)
Path("results/2026-12-13-joint-flood/real/geo_types.json").write_text(json.dumps(out, indent=1))
Path("results/2026-12-13-joint-flood/sim/fit_check_27_types_v2.json").write_text(json.dumps(out, indent=1))  # the scheduler's done marker
