"""Placebo counts (16 Dec 2026, coordinator): SEA technological events without water transport and spills (k3.EVENT_SET["DRY"]), 2000 to the latest year,
by type and country, and by what could place them: EM-DAT's own admin-unit coding, Geo-Disasters, a non-empty Location text. Floods alongside for
comparison. Counts only; no record content is written. Run: pixi run python -I experiments/joint_flood/placebo_counts.py
"""

import sys
from pathlib import Path

sys.path.insert(0, "experiments/spatial_hazard")
sys.path.insert(0, "experiments/gp_part2")
import district_field_k3 as k3
import polars as pl
import space_time as st

from climate_risk.config.registry import load_place, resolve_isos
from climate_risk.data.geo_disasters import load_resolved_units
from climate_risk.data_functions.emdat_processing import load_emdat_events

isos = sorted(resolve_isos(load_place("sea")))
ev = load_emdat_events(st.CACHE).filter(pl.col("ISO").is_in(isos) & (pl.col("date").dt.year() >= 2000))
print("EM-DAT columns that may hold places:", [c for c in ev.columns if any(w in c.lower() for w in ("admin", "location", "lat", "lon", "gaul"))])
gd = set(load_resolved_units(isos, st.CACHE)["DisNo."])
adm = next((c for c in ev.columns if c.lower().startswith("admin")), None)
loc = next((c for c in ev.columns if c.lower() == "location"), None)
for label in ("DRY", "K3"):
    e = ev.filter(k3.EVENT_SET[label]).with_columns(
        pl.col("DisNo.").is_in(sorted(gd)).alias("geo_disasters"),
        (pl.col(adm).is_not_null() & (pl.col(adm).cast(pl.String).str.len_chars() > 2)).alias("emdat_admin") if adm else pl.lit(False).alias("emdat_admin"),
        (pl.col(loc).is_not_null() & (pl.col(loc).cast(pl.String).str.len_chars() > 0)).alias("location_text") if loc else pl.lit(False).alias("location_text"),
    )
    print(f"\n{label}: {e.height} events, last year {int(e['date'].dt.year().max())}; with EM-DAT admin units {int(e['emdat_admin'].sum())}, "
          f"in Geo-Disasters {int(e['geo_disasters'].sum())}, with Location text {int(e['location_text'].sum())}")
    with pl.Config(tbl_rows=60, tbl_cols=20):
        print(e.group_by("Disaster Type").agg(pl.len().alias("events"), pl.col("emdat_admin").sum(), pl.col("geo_disasters").sum(), pl.col("location_text").sum()).sort("events", descending=True))
        print(e.group_by("ISO").agg(pl.len().alias("events"), pl.col("emdat_admin").sum(), pl.col("geo_disasters").sum(), pl.col("location_text").sum()).sort("ISO"))

Path("results/2026-12-13-joint-flood/sim/fit_check_27_counts.json").write_text("{}")  # scheduler done marker
