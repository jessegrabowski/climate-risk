"""Task 10c sensitivity: score the JOINT model's flood-only field as a key on the 2013-2018 floods (gain vs population 2005), like K3. Output part1c_joint_gain.csv."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments/spatial_hazard")
import district_field_eval as ev
import district_field_k3 as k3
import space_time as st

geo = st.build_geography(ev.ISOS)
saved = pd.read_parquet(k3.FOOT / "sea_atoms_pop.parquet")
iso_arr, k0 = saved["iso"].to_numpy(), saved["pop2005"].to_numpy().astype(float)
test = k3.build_record(geo, k3.EVENT_SET["K3"], 2013, 2018)
rows = [(iso_arr[np.asarray(u)[0]], np.asarray(u), int(test["multiplicity"][i])) for i, (lvl, _, u) in enumerate(test["keys"]) if lvl != "ADM0" for u in [test["unions"][i]]]
j = pd.read_csv(ev.RES / "JOINT_field.csv")
t = pd.concat([ev.gain_table("JOINT flood-only", rows, iso_arr, j["field_flood_share"].to_numpy(), k0), ev.gain_table("JOINT shared (names)", rows, iso_arr, j["field_shared_share"].to_numpy(), k0)])
t.to_csv(ev.RES / "part1c_joint_gain.csv", index=False)
print(t.round(3).to_string(index=False))
