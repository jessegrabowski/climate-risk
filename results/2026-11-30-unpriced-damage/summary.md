# Damage model: disasters without a loss figure (queue Q5)

**Answer: modelling the chance of a priced loss from the hazards (b) predicts left-out country-years much better than the published single chance (a). But its dollar totals are about 3.5 times what was recorded, so the expected losses below are not reliable levels. Use (b) for relative changes and treat every dollar figure with caution.**

7,591 country-years: 1,665 with a priced loss, 1,809 with a disaster but no loss figure, 4,117 with neither.

| Version | Chance of a loss | Unpriced disaster years |
|---|---|---|
| a (published) | one number for all country-years | counted as no loss |
| b | from the main model's covariates | counted as no loss |
| c | as b | left out |
| d (extra) | chance of any recorded disaster | counted as losses of unknown size |

The **size** of a priced loss is the same model in all four (it learns only from priced years), so none predicts left-out loss sizes better than another. They differ only in the chance.

## Predicting whether a left-out country-year has a priced loss (score gain over a, standard error)
| Test | b | c | d |
|---|---|---|---|
| Leave-one-out, all years | 1,413 (47) | - | - |
| Fit 1990-2010, predict 2011-2023 | 388 (28) | 148 (42) | -609 (54) |

Predicted priced-loss years 2011-2023 (observed 515): a 599, b 577, c 855, d 1,347. c and d aim at "was there a loss", not "was it priced", so they score worse here by design; no data can check their extra losses.

Hazards raise the chance too (b, per standard deviation, 89%): rain 0.37 (0.30 to 0.44), cyclone share 0.37 (0.30 to 0.45), storm rain 0.55 (0.45 to 0.65), river flow 0.19 (0.11 to 0.26).

## Expected yearly loss, average over 2014-2023 conditions (million US$; middle estimate, 89% range)
| | a | b | c | d | Recorded priced average | Priced / unpriced years |
|---|---|---|---|---|---|---|
| Laos | 88 (27-172) | 142 (34-295) | 281 (87-564) | 336 (103-665) | 31 | 4 / 6 |
| Nepal | 57 (22-103) | 106 (38-197) | 231 (83-411) | 254 (93-451) | 120 | 5 / 5 |
| Costa Rica | 125 (45-230) | 202 (56-386) | 369 (110-669) | 457 (161-842) | 24 | 1 / 6 |
| Burkina Faso | 39 (7-87) | 25 (3-64) | 59 (6-141) | 130 (26-294) | 4 | 1 / 3 |
| Zambia | 67 (10-168) | 19 (1-59) | 61 (2-180) | 231 (37-590) | 0 | 0 / 5 |
| Morocco | 62 (15-122) | 59 (12-131) | 96 (22-201) | 160 (41-322) | 41 | 1 / 2 |

Ten years is a short record for losses with rare large values, so a gap in one country is weak evidence.

## Why the dollar levels are doubtful (all 1981-2023 rows)
| | Total priced loss, billion US$ |
|---|---|
| Recorded | 4,455 (3,147 without the 10 largest) |
| Predicted by a | 4,190 (3,220 to 5,208) |
| Predicted by b | 15,756 (11,685 to 19,842) |

- Typical sizes fit reasonably: 44% of recorded losses lie below their predicted middle (should be 50%), 93% below the 90% point.
- The average of a log-normal with this much spread (sigma about 2) is about 7 times its middle, so totals hang on the upper tail. With the median in place of the mean, the figures are about 8 times smaller.
- b gives high chances to exactly the countries with large predicted losses, which inflates its total. a's total matches, but its chance is wrong country by country. Likely cause (not tested): one spread for all countries is too wide for the largest losses.

## For Q6
Relative changes from b, with a and d beside them. A better size tail (spread that varies by country or size) is the obvious next step.

Files: `occurrence_models.csv`, `forecast_scores.csv`, `comparisons.csv`, `expected_loss.csv`, `calibration_*.csv`, `rows.csv`. Code: `experiments/main_spec/unpriced.py`, `calibration.py`.
