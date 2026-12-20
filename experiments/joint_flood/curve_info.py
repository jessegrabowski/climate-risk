"""How much do the simulated records say about each segment of the terrain curve? No real flood record is used."""
import sys
import numpy as np
sys.path.insert(0, "experiments/joint_flood")
import model as jm
import simulate as sm

g = sm.geometry()
Lb = g["Lb"].astype(float)  # unit x bin x segment
S = Lb.shape[2]
v = g["views"].astype(float)
binsum = v.sum(0)
print("share of all pixel-views in bins that reach segment j:", [round(float((v * (Lb[g["unit"]][:, :, j] > 0)).sum() / v.sum()), 3) for j in range(S)])
print("mean loading per bin (unit 0), segments 7-10:\n", np.round(Lb[0][:, 7:], 2)[-16:])
for i in (3, 5, 8, 9, 10, 13):
    t, d, tr = sm.simulate(g, i)
    K = d["K"]
    tot = K.sum()
    reach = [(K * (Lb[g["unit"]][:, :, j] > 0)).sum() / tot for j in range(S)]
    # flooded looks the curve term actually counts (BIN_WEIGHT per district-event), reaching segment j
    Kt = K.sum(1)
    w = np.minimum(jm.BIN_WEIGHT * g["n_obs"], Kt)[:, None] * K / np.maximum(Kt, 1)[:, None]
    cnt = [(w * (Lb[g["unit"]][:, :, j] > 0)).sum() for j in range(S)]
    print(f"set {i:2d} flooded share reaching segment:", np.round(reach, 4), "| counted looks, segments 6-10:", np.round(cnt[6:], 1))
