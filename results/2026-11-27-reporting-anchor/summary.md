# Anchoring EM-DAT reporting on physical storms (task 27 Nov, part 4d)

**Verdict: FAIL, in 4a and 4c, on all years and on 1990 onward.** With the storm-based correction, the geophysical temperature slope turns clearly negative. A climate term should be zero there. Nothing here should drive scenarios.

## 1. Detection trend from storms
Physical storms: IBTrACS storms reaching 17.5 m/s over populated cells of a country. Recorded: EM-DAT "tropical cyclone" events. 1,195 country-years with a storm, 88 countries: 3,253 physical, 1,525 recorded. Per physical storm, recorded events rose from 0.30 (1981-85) to 0.58 (2021-23).

Detection level relative to the 2015-2023 average (1.00), 89% intervals:

| Year | Reporting covariates + year-2000 step (as specified) | Free year effect (storm data alone) |
|---|---|---|
| 1981 | 0.72 (0.62 to 0.81) | 0.61 (0.46 to 0.77) |
| 1990 | 0.72 (0.63 to 0.82) | 0.75 (0.62 to 0.88) |
| 1999 | 0.72 (0.63 to 0.81) | 0.88 (0.74 to 1.02) |
| 2000 | 0.96 (0.82 to 1.10) | 0.88 (0.74 to 1.01) |
| 2010 | 1.08 (1.01 to 1.14) | 0.95 (0.82 to 1.08) |
| 2023 | 0.96 (0.93 to 0.99) | 1.04 (0.92 to 1.16) |

- The specified model is flat, then jumps in 2000: internet and mobile use were near zero earlier, so the step does the work. The free version rises gradually and predicts slightly better (LOO +6 ± 4, weak).
- Slopes: internet **-0.40** (-0.63 to -0.14), mobile +0.42 (0.13 to 0.71), step +0.51 (0.19 to 0.83). A negative internet effect on detection is not believable; the two series move together.
- Similar with all EM-DAT storm types (pre-2000 level 0.80) and with income and population added (0.72).
- "Detection" here also contains any change in how often a storm does enough harm to be listed.

## 2. Floods and geophysical events, with global temperature (GMST)
Flood and geophysical rates are multiplied by the storm-based detection level of that country-year. Slopes per standard deviation (0.26 °C all years, 0.21 °C from 1990).

| Reporting correction | Years | Flood | Geophysical | Pass |
|---|---|---|---|---|
| **Storm anchor (4a)** | all | 0.26 (0.20 to 0.31) | **-0.20** (-0.29 to -0.10) | no |
| **Storm anchor + hazards (4c)** | all | 0.19 (0.14 to 0.25) | **-0.18** (-0.28 to -0.09) | no |
| **Storm anchor (4a)** | 1990+ | 0.08 (0.02 to 0.13) | **-0.23** (-0.33 to -0.14) | no |
| **Storm anchor + hazards (4c)** | 1990+ | 0.01 (-0.05 to 0.07) | **-0.21** (-0.31 to -0.12) | no |
| Check: free reporting covariates | all / 1990+ | 0.32 / 0.11 | -0.16 / -0.23 | no / no |
| Check: no correction | all | 0.42 (0.36 to 0.47) | -0.06 (-0.16 to 0.02) | yes |
| Check: no correction | 1990+ | 0.19 (0.14 to 0.24) | -0.14 (-0.23 to -0.05) | no |

- **The correction does change the flood slope:** down about 40% on all years and 60% from 1990; with local hazards from 1990 it is gone.
- Geophysical records rose less than the correction implies, so their temperature slope turns negative to offset it. The storm trend does not carry over to them, at least in this set-up.
- No correction at all also fails from 1990, so a weaker correction is unlikely to pass.
- LOO against the year-effect model: 4a -25 ± 14 (all), -13 ± 11 (1990+); 4c -34 ± 13, -19 ± 10. No correction is worse: -70 ± 15, -38 ± 11.
- Heavy rain stays strong for floods (0.44 to 0.46); cyclone share adds nothing positive for floods.

## Limits
- The detection level enters the flood models as a fixed number; its uncertainty is not included, so flood intervals are too narrow.
- 175 recorded cyclones fall in country-years with no physical storm and were left out; 85 country-years record more cyclones than physical storms.
- Rows: 6,789 (all) and 5,476 (1990+), as in part 4. Floods only, so slopes differ from part 4's all-hydro ones. No priors tuned. No divergences; largest r_hat 1.03; 1 to 4 rows per fit have Pareto k above 0.7.

Tables: `detection_*.csv`, `storm*.csv`, `slopes.csv`, `verdict.csv`, `loo.csv`, `models.csv`. Code: `experiments/tropical_cyclones/storm_cells.py`, `experiments/reporting_anchor/anchor.py`.
