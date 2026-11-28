# Does the storm excess survive other earthquake rules? (task 28 Nov d, part 2)

**Answer: mostly, but not under every rule. The storm rise stays above the earthquake rise under two of the three other rules (1.44 and 1.61, against 1.44 before). With 100 km and 1 million people it falls to 1.17 (0.78 to 1.65), which no longer separates the two hazards.**

Rules: magnitude 6+, depth to 70 km, at least N people within the radius; matched one to one to EM-DAT within 3 days. Physical cases 1981-2025; the models use 1981-2023 rows with GDP. Changes are 2015-23 divided by 1981-89 (median, 89% interval).

| | 50 km, 100,000 (27b) | 100 km, 100,000 | 100 km, 1 million | 50 km, 1 million |
|---|---|---|---|---|
| Physical cases | 882 | 1,894 | 670 | 133 |
| Matched to EM-DAT | 332 (38%) | 477 (25%) | 260 (39%) | 87 (65%) |
| Matched share, 1981-89 to 2015-23 | 31% to 45% | 21% to 30% | 27% to 48% | 62% to 71% |
| Earthquake recording change | 1.12 (0.91-1.46) | 1.11 (0.90-1.39) | 1.38 (0.96-1.91) | 1.00 (0.65-1.34) |
| **Storm / earthquake**, storm with 28c measures | **1.44 (1.00-1.78)** | **1.44 (1.06-1.78)** | **1.17 (0.78-1.65)** | **1.61 (1.03-2.22)** |
| Same, with country effects | 1.46 (1.09-1.83) | 1.46 (1.09-1.80) | 1.32 (0.87-1.76) | 1.58 (1.00-2.18) |
| Chance storm rose more (without / with country effects) | 96% / 97% | 98% / 98% | 73% / 86% | 97% / 96% |
| Storm / earthquake, storm without measures | 1.68 (1.20-2.09) | 1.68 (1.25-2.09) | 1.36 (0.88-1.90) | 1.89 (1.19-2.57) |
| Of the 50 deadly quakes unmatched in 27b, now matched | - | 21 | 1 | 0 |
| All quakes with 100+ deaths unmatched (of 135) | 50 | 29 | 64 | 105 |

- **No rule is clearly right.** Wider radius catches more damaging quakes (100 km, 100,000 misses the fewest deadly ones) but adds many that do no recordable harm. Raising the minimum to 1 million misses more deadly quakes.
- The one rule that weakens the result needs 1 million people within 100 km: there the listed share of earthquakes itself rose from 27% to 48%.
- The 27b rule rerun here gives 1.44 (1.00 to 1.78); 28c reported 1.44 (1.03 to 1.79). The gap in the lower end is sampling noise from a separately fitted earthquake curve.

## Limits
- The storm curve is the saved 28c fit; the earthquake curve is refitted per rule and the two are paired as independent.
- The 50 km, 1 million rule has only 88 country-years (120 cases): wide intervals.
- Divergences 2 to 27 per fit (of 8,000 draws), largest r_hat 1.006. Priors unchanged.
- Rules were fixed by the task; no others were tried.

Files: `rules.csv`, `changes.csv`, `models.csv`. Code: `experiments/recording_anchor/sensitivity.py`.
