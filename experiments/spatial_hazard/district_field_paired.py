"""Task 10c extra (reported only): PAIRED per-event difference, score(K3) - score(K3-dry), on the 133 named floods of 2013-2018, pooled and per country. Output part1c_paired.csv."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments/spatial_hazard")
import district_field_eval as ev
import district_field_k3 as k3
import space_time as st

geo = st.build_geography(ev.ISOS)
saved = pd.read_parquet(k3.FOOT / "sea_atoms_pop.parquet")
iso_arr = saved["iso"].to_numpy()
test = k3.build_record(geo, k3.EVENT_SET["K3"], 2013, 2018)
rows = [(iso_arr[np.asarray(u)[0]], np.asarray(u), int(test["multiplicity"][i])) for i, (lvl, _, u) in enumerate(test["keys"]) if lvl != "ADM0" for u in [test["unions"][i]]]
t = ev.gain_table("K3 minus K3-dry", rows, iso_arr, ev.read("K3")["share_mean"].to_numpy(), ev.read("DRY")["share_mean"].to_numpy())
t.to_csv(ev.RES / "part1c_paired.csv", index=False)
print(t.round(3).to_string(index=False))
