"""Check (a): paired held-out score difference of each variant against H, with 89% bootstrap interval over events. Usage: ``pixi run python -I experiments/fine_flood/pilot_report_a.py MAR ESP``"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd

RES = Path("results/2026-12-08-fine-flood/pilot")
rng = np.random.default_rng(1)
rows = []
for iso in sys.argv[1:]:
    cv = pd.concat([pd.read_csv(f) for f in sorted(RES.glob(f"cv_{iso}_*.csv"))])
    w = cv.pivot(index="DisNo", columns="variant", values="score")
    for v in [c for c in w.columns if c != "H"]:
        d = (w[v] - w["H"]).dropna().to_numpy()
        m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
        rows.append(
            dict(
                iso=iso,
                variant=v,
                n_events=len(d),
                mean_score=w[v].mean(),
                H_score=w["H"].mean(),
                diff=d.mean(),
                lo89=np.quantile(m, 0.055),
                hi89=np.quantile(m, 0.945),
                passes=bool(np.quantile(m, 0.055) > 0),
            )
        )
out = pd.DataFrame(rows)
out.to_csv(
    RES / "check_a_" + "_".join(sys.argv[1:]) + ".csv" if False else RES / f"check_a_{'_'.join(sys.argv[1:])}.csv",
    index=False,
)
print(out.round(3).to_string())
