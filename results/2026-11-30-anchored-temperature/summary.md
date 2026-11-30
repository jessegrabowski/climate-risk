# Temperature with measured recording instead of a year effect (task 27 Nov b, part 4, second half)

**Answer: no usable temperature signal. With the place-matched recording curve the test FAILS (hydro slope near zero). With the date-only curve the hydro slope is clearly negative, which passes the written rule on all years but is not evidence that warming reduces disasters; it fails from 1990. The result depends on how recording is measured. Do not use a temperature slope for scenarios.**

Disaster counts are multiplied by the measured recording level (flood curve for hydro, earthquake curve for earthquakes); its uncertainty is carried through 12 draws. Slopes are per standard deviation of global temperature (0.27 degrees C; 0.23 from 1990), 89% intervals.

| Recording curve | Years | Hydro | Earthquake (placebo) | Rule | LOO against year-effect model (se) |
|---|---|---|---|---|---|
| Place | 1981-2023 | 0.03 (-0.06 to 0.11) | -0.04 (-0.15 to 0.07) | fail | +28 (14) |
| Place | 1990-2023 | 0.01 (-0.08 to 0.10) | -0.10 (-0.21 to 0.01) | fail | -10 (12) |
| Date only | 1981-2023 | -0.25 (-0.34 to -0.16) | -0.02 (-0.15 to 0.11) | pass | -53 (25) |
| Date only | 1990-2023 | -0.18 (-0.26 to -0.10) | -0.09 (-0.22 to 0.03) | fail | -62 (22) |

- Rule: earthquake interval includes 0, its mean is under a third of the hydro one, and the hydro interval excludes 0.
- The place curve predicts at least as well as a year effect; the date curve predicts clearly worse (the loss is in the hydro counts).
- Local hazards barely move. Hydro: heavy rain 0.46 to 0.52, cyclone share 0.41 to 0.45. Heavy rain stays negative for earthquakes (-0.11 to -0.13), the known open placebo problem.

## Do physical floods and storms themselves follow global temperature?
No GMST trend can be told from zero. Change in yearly count per 1 degree C (89%), with RONI (El Nino) as control and independent year noise:

| Series | From 1981 | From 1990 |
|---|---|---|
| All river floods | +2% (-18 to +28) | +21% (-8 to +59) |
| Floods with 10,000+ people near | +6% (-16 to +35) | +32% (-2 to +74) |
| Cyclones over countries | -1% (-13 to +12) | -4% (-20 to +14) |

- Comparison: CMIP6 5-day rain rises about 3% per degree of local warming in the middle country (28 Nov check). That is well inside both flood ranges, so these data neither support nor rule it out. It is a different quantity from flood counts.
- CLIMADA's storm rescaling gives a small fall in total frequency by 2050 (median -2% to -10% by basin, all four quoted ranges include zero). Same sign as observed, both uncertain.
- El Nino: storms -3% (-5 to -0) per unit from 1981; not clear from 1990.

## Limits
- The place rule changes in 2000 (see the flood-recording summary); neither curve is clean.
- Only the yearly curve is used as recording level, not how countries differ in recording. The flood curve is applied to all hydro disasters, storms included.
- Mixing is weak for the two GDP terms (r_hat up to 1.24 within single fits); temperature slopes have r_hat up to 1.06 and 12 fits are pooled. Rain and cyclone slopes are fine. No divergences; 4-11 cells with Pareto k above 0.7.
- 10,000+ people near also moves with population growth. No priors tuned.
- Rows: 7,710 country-years (1981-2023) and 6,365 (1990 on).

Files: `slopes.csv`, `verdict.csv`, `loo.csv`, `models.csv`, `rows.csv`, `physical_trends.csv`. Code: `experiments/reporting_anchor/anchored.py`, `physical_trends.py`.
