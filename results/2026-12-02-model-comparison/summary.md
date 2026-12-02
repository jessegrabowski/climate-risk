# New model against the one we started with (graphs and future loss tables)

**Answer: the new setup predicts better on every part, including years it never saw, and its simulated losses bracket the record where the old setup's ran about six times too high. It is not uniformly better: today's dollar levels are still 2.7 to 4.6 times the record for Laos, Burkina Faso and Costa Rica, and for Laos's future 100-year loss the two models roughly agree.**

"Old" is the published specification as the repository ported it: CO2 and precipitation deviation, one constant chance of a loss, one loss spread, and a yearly loss drawn as a count of events times a country-year's total loss, with its own trend forecast of population, income and CO2 (no pathway to choose). "New" is the current setup on SSP paths.

## Graphs (`graphs/`)
| File | What it shows |
|---|---|
| `01_predictive_gains.png` | Score gains over the old model on counts, whether a loss is priced, and loss size, on all rows and on 2011-23 held out: counts +310 and +139, chance of a priced loss +1,413 and +388, size +87 and +28, each larger than twice its standard error |
| `02_placebo_test.png` | The old CO2 term gets the same effect on earthquakes (0.55) as on floods (0.52); the four new climate measures show 0.20 to 0.59 on floods and storms and about 0 on earthquakes |
| `03_total_losses.png` | Simulated total loss 1981-2023: old median 26,900 billion US$ (9,100 to 118,000) against 4,455 recorded; new 4,570 (3,660 to 5,890). Held out 2011-23: 1,480 to 3,470 against 2,162 recorded |
| `04_loss_size_calibration.png` | Where recorded losses fall in the predicted size range: new model's worst miss 2.4 points against 6.0 for the old (a modest gain) |
| `05_levels_vs_record.png` | Expected yearly loss 2014-23 against the record, by country |
| `06_future_curves_2050.png` | Old and new loss curves for 2050, in US$ and as a share of GDP, for Laos, India and Morocco |

## Future yearly loss exceeded once in 10, 50, 100 and 200 years (median)
Same layout for old and new, 2025 US$. 2023 is today; the new model's 2023 column is the same for both pathways. Bands, % of GDP and the pooled predictive levels are in `side_by_side.xlsx` and `side_by_side.csv`.

### Laos, million US$ (median)

| Year | Old model: 10-yr | Old model: 50-yr | Old model: 100-yr | Old model: 200-yr | New model, SSP2-4.5: 10-yr | New model, SSP2-4.5: 50-yr | New model, SSP2-4.5: 100-yr | New model, SSP2-4.5: 200-yr | New model, SSP5-8.5: 10-yr | New model, SSP5-8.5: 50-yr | New model, SSP5-8.5: 100-yr | New model, SSP5-8.5: 200-yr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| today (2023) | 31 | 760 | 1,763 | 3,630 | 69 | 993 | 1,792 | 2,912 | 69 | 993 | 1,792 | 2,912 |
| 2030 | 54 | 1,142 | 2,606 | 5,346 | 178 | 1,635 | 2,807 | 4,382 | 160 | 1,549 | 2,686 | 4,243 |
| 2035 | 69 | 1,380 | 3,158 | 6,404 | 238 | 1,929 | 3,261 | 5,062 | 202 | 1,794 | 3,071 | 4,774 |
| 2040 | 88 | 1,677 | 3,804 | 7,732 | 298 | 2,250 | 3,751 | 5,766 | 315 | 2,338 | 3,922 | 6,013 |
| 2050 | 132 | 2,378 | 5,376 | 10,902 | 470 | 3,062 | 5,010 | 7,560 | 591 | 3,596 | 5,838 | 8,748 |

### India, billion US$ (median)

| Year | Old model: 10-yr | Old model: 50-yr | Old model: 100-yr | Old model: 200-yr | New model, SSP2-4.5: 10-yr | New model, SSP2-4.5: 50-yr | New model, SSP2-4.5: 100-yr | New model, SSP2-4.5: 200-yr | New model, SSP5-8.5: 10-yr | New model, SSP5-8.5: 50-yr | New model, SSP5-8.5: 100-yr | New model, SSP5-8.5: 200-yr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| today (2023) | 40 | 604 | 1,321 | 2,610 | 32 | 79 | 105 | 137 | 32 | 79 | 105 | 137 |
| 2030 | 63 | 961 | 2,103 | 4,172 | 51 | 121 | 161 | 207 | 53 | 127 | 169 | 219 |
| 2035 | 76 | 1,151 | 2,524 | 5,004 | 60 | 141 | 186 | 240 | 66 | 156 | 208 | 266 |
| 2040 | 90 | 1,369 | 3,009 | 5,976 | 70 | 165 | 218 | 282 | 85 | 198 | 261 | 334 |
| 2050 | 126 | 1,899 | 4,175 | 8,302 | 98 | 227 | 301 | 385 | 125 | 288 | 378 | 486 |

### Morocco, million US$ (median)

| Year | Old model: 10-yr | Old model: 50-yr | Old model: 100-yr | Old model: 200-yr | New model, SSP2-4.5: 10-yr | New model, SSP2-4.5: 50-yr | New model, SSP2-4.5: 100-yr | New model, SSP2-4.5: 200-yr | New model, SSP5-8.5: 10-yr | New model, SSP5-8.5: 50-yr | New model, SSP5-8.5: 100-yr | New model, SSP5-8.5: 200-yr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| today (2023) | 12 | 532 | 1,303 | 2,793 | 0 | 399 | 918 | 1,738 | 0 | 399 | 918 | 1,738 |
| 2030 | 39 | 1,090 | 2,551 | 5,326 | 0 | 469 | 1,058 | 1,985 | 0 | 503 | 1,115 | 2,072 |
| 2035 | 54 | 1,309 | 3,060 | 6,329 | 0 | 566 | 1,233 | 2,260 | 0 | 557 | 1,218 | 2,242 |
| 2040 | 70 | 1,580 | 3,647 | 7,555 | 0.5 | 646 | 1,383 | 2,510 | 0 | 652 | 1,417 | 2,557 |
| 2050 | 110 | 2,216 | 5,041 | 10,291 | 8.6 | 871 | 1,848 | 3,275 | 4.9 | 897 | 1,863 | 3,306 |

## Read before using
- **The old India and Morocco numbers are not usable as dollar losses:** India's old 100-year loss in 2050 is US$4.2 trillion (24% of its GDP); the new model gives 0.30 trillion (2.1%). Part of the old model's inflation is that the port multiplies a count of events by a country-year's total loss, which counts losses more than once. This is a flaw in how the old curves were built here, not a finding about the paper.
- **Laos old curves are rebuilt, not the paper's:** no Laos forecast was saved, so I refitted it the same way as India's and Morocco's (no divergences, largest r_hat 1.02; the data now carries an empty 2026 row, which I dropped). Its curves differ from the February paper's table (paper 2030: 10-year 57, 100-year 1,188 million; rebuilt: 54 and 2,606). The paper's own table has no 200-year level.
- **The new model is not right everywhere:** against the 2014-23 record its expected yearly loss is about equal for India (1.0 times) and Morocco (1.0), but 1.8 times for Southeast Asia, 2.7 for Laos, 4.5 for Burkina Faso, 4.6 for Costa Rica and 0.6 for Nepal. Its long return periods cannot be tested on 13 years.
- **Not like for like:** old bands hold posterior spread only, the new ones add climate-model spread. "Today" for the old model is the observed covariates of 2023; for the new one, weather averaged over 1981-2023. The old model was not refitted on 1990-2010, so it has no held-out total in graph 03, and its loss-size calibration is in-sample.
- The new tables use the SSP growth in population and income (licensed data, derived values only); the old model's trend forecast gives India GDP per head of about US$7,400 (2015 prices) in 2050.

Code: `experiments/comparison/` (`old_curves.py`, `new_curves.py`, `graph_data.py`, `graphs.py`, `tables.py`, `climate_economy_lao.py`).
