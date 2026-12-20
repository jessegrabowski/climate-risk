"""Step 1: DesInventar flood coverage per country. Writes results/2026-12-13-joint-flood/desinventar-coverage-2026-12-13.csv."""

import calendar
from datetime import date
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "2026-12-13-joint-flood"
FLOOD = {"vnm": ["Lũ", "Lũ quét"], "mar": ["Inondation"], "tun": ["INONDATION"], "esp": ["INUNDACIÓN", "AVENIDA"],
         "cri": ["Inundación", "Avenida torrencial"], "npl": ["FLOOD"]}
ISO3 = {"vnm": "VNM", "mar": "MAR", "tun": "TUN", "esp": "ESP", "cri": "CRI", "npl": "NPL", "lao": "LAO"}
LOSS = {"deaths": "muertos", "affected": "afectados", "houses_destroyed": "vivdest", "damage_usd": "valorus",
        "damage_local": "valorloc", "hectares": "nhectareas"}

def mk(y, m, d):
    m = min(max(m or 1, 1), 12)
    return date(y, m, min(max(d or 1, 1), calendar.monthrange(y, m)[1]))


em = (pl.read_excel(ROOT / "data" / "emdat.xlsx", infer_schema_length=0)
      .filter(pl.col("Disaster Type") == "Flood")
      .select(["ISO", pl.col("Start Year").cast(pl.Int32, strict=False).alias("y"),
               pl.col("Start Month").cast(pl.Int32, strict=False).alias("m"),
               pl.col("Start Day").cast(pl.Int32, strict=False).alias("d")]).drop_nulls(["y"]))
em_dates = {}
for iso, y, m, d in em.iter_rows():
    em_dates.setdefault(iso, []).append(mk(y, m, d).toordinal())

rows = []
for iso, types in FLOOD.items():
    df = pl.read_csv(OUT / f"di_{iso}.csv", infer_schema_length=0)
    n_all = df.height
    f = df.filter(pl.col("evento").is_in(types)).with_columns(
        pl.col("fechano").cast(pl.Int32, strict=False).alias("y"),
        pl.col("fechames").cast(pl.Int32, strict=False).alias("m"),
        pl.col("fechadia").cast(pl.Int32, strict=False).alias("d"))
    f2000 = f.filter(pl.col("y") >= 2000)
    lv = {k: float((f2000[k].fill_null("") != "").mean()) if f2000.height else float("nan") for k in ["level0", "level1", "level2"]}
    row = {"iso3": ISO3[iso], "records_all": n_all, "flood_records": f.height, "flood_records_2000plus": f2000.height,
           "year_min": f2000["y"].min(), "year_max": f2000["y"].max(),
           "share_finest_level0_only": 1 - lv["level1"] if f2000.height else None,
           "share_level1": lv["level1"], "share_level2": lv["level2"]}
    for k, c in LOSS.items():
        row[f"share_{k}_positive"] = float((f2000[c].cast(pl.Float64, strict=False).fill_null(0) > 0).mean()) if f2000.height else None
    ed = sorted(em_dates.get(ISO3[iso], []))
    hit = 0
    for y, m, d in f2000.select(["y", "m", "d"]).iter_rows():
        if y is None:
            continue
        o = mk(y, m, d).toordinal()
        hit += any(abs(o - e) <= 15 for e in ed)
    row["share_within15d_of_emdat_flood_country_level"] = hit / f2000.height if f2000.height else None
    row["emdat_floods_in_di_years"] = sum(1 for e in ed if f2000["y"].min() is not None and f2000["y"].min() <= date.fromordinal(e).year <= f2000["y"].max())
    rows.append(row)
rows.append({"iso3": "LAO", "records_all": 0, "flood_records": 0, "flood_records_2000plus": 0})
pl.DataFrame(rows, infer_schema_length=None).write_csv(OUT / "desinventar-coverage-2026-12-13.csv")
print(pl.DataFrame(rows, infer_schema_length=None).to_pandas().round(2).T.to_string() if False else pl.DataFrame(rows, infer_schema_length=None))
