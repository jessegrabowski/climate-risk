# Very large losses in the damage model

**Answer: fixed for the totals, not for every level. Letting loss sizes lean to the low side and spread less where losses are large brings expected losses for 1981-2023 from about 15,600 to 4,600 billion US$ against 4,455 recorded. Single countries and short periods can still be several times off. Counts and drought results are unchanged.**

## Why the old model overshot
It gave ln(loss) one symmetric spread. In its residuals the spread falls as the predicted loss grows (2.3 in the lowest fifth, 1.5 in the highest) and ln(loss) leans low (skew -0.6). So it put too much weight on huge losses exactly where means were largest (USA, China, India, Japan).

## Four size models (billion US$; ranges are 89% of simulated totals)
| Model | 1981-2023 (recorded 4,455) | 2011-23 predicted from 1990-2010 (recorded 2,162) | LOO gain over old (SE) |
|---|---|---|---|
| Old: one spread | 8,135-30,167 | 3,653-30,455 | 0 |
| Spread follows size | 4,783-8,683 (misses) | 1,955-5,060 | 26 (10) |
| Skewed | 4,240-8,832 | 1,682-6,270 | 60 (12) |
| **Both (chosen)** | **3,658-5,888** | **1,478-3,467** | **87 (12)** |

Rule, fixed before any fit: the recorded total must lie in both ranges; then best LOO, unless a simpler acceptable model is within 2 SE (skewed is 27 (8) behind). The chosen model also predicts held-out 2011-23 loss sizes better than the old one (+28, SE 7), and recorded losses fall where it says: 9% below its 10% point, 48% below the median, 96% below the 95% point.

Chosen model: spread changes by -9% (-11 to -7) per unit of predicted ln(loss); skew -2.5 (-2.8 to -2.0). Hazard effects are slightly smaller than before: wettest 5 days 0.33 (0.25-0.40), cyclone share 0.19 (0.12-0.26), storm rain 0.31 (0.22-0.38), river flow 0.20 (0.13-0.27).

## Scenarios rerun (`scenarios/`)
Today's yearly loss (2023 population, income and recording; version b): Southeast Asia 22 -> **7.2 billion** (4.8-10.3), Laos 137 -> **81 million** (26-161), Nepal 90 -> 59 (23-104). Loss ratios are mostly a little lower than before (median over cases 1.29 -> 1.25).

| Loss ratio to today, version b, 89% (version a) | 2 C | 4 C | SSP2-4.5, 2041-60 | SSP5-8.5, 2081-2100 |
|---|---|---|---|---|
| Laos | 1.3, 1.0-1.5 (1.15) | 2.0, 1.0-3.0 (1.5) | 1.4, 0.8-1.8 (1.2) | 2.7, 0.6-4.7 (1.8) |
| Nepal | 1.2, 1.0-1.5 (1.1) | 1.8, 1.1-3.0 (1.4) | 1.4, 0.9-2.1 (1.2) | 2.1, 1.1-8.0 (1.5) |
| Costa Rica | 1.1, 0.7-1.3 (1.0) | 1.2, 0.4-2.1 (1.1) | 1.1, 0.8-1.8 (1.1) | 1.2, 0.2-2.0 (1.1) |
| Burkina Faso | 1.3, 0.8-2.1 (1.1) | 1.9, 0.5-7.6 (1.4) | 1.6, 0.9-2.5 (1.3) | 2.4, 0.3-15 (1.6) |
| Zambia | 1.3, 1.1-1.7 (1.1) | 2.0, 0.7-3.3 (1.4) | 1.3, 0.5-1.8 (1.1) | 2.7, 0.8-5.2 (1.6) |
| Morocco | 0.9, 0.8-1.0 (0.9) | 0.7, 0.5-1.0 (0.8) | 0.9, 0.7-1.4 (0.95) | 0.6, 0.4-1.0 (0.8) |
| Southeast Asia | 1.1, 1.0-1.3 (1.1) | 1.5, 1.1-2.1 (1.4) | 1.2, 1.0-1.5 (1.2) | 1.7, 0.8-4.2 (1.6) |

Laos against the paper (million US$, single pooled values, no interval): once in 10 years, today 79 / 81 (b / a), SSP2-4.5 2041-60 159 / 102; once in 100 years, 2,000 / 1,610, then 2,780 / 1,980. Paper 2018 -> 2055: 52 -> 117 and 1,196 -> 2,134 (not like for like).

## Where it still misses
- **The 1980s:** recorded 344 billion, expected 700 (simulated 465-1,071). Totals for 1991-2000, 2001-10 and 2011-23 fit.
- **Case countries, 2014-23, yearly million US$** (recorded; expected with the range of the expected value, which is narrower than what ten years can produce): Laos 31; 83 (27-149). Nepal 120; 69 (27-115). Costa Rica 24; 111 (41-188). Burkina Faso 4; 19 (3-42). Zambia 0; 12 (1-31). Morocco 41; 40 (10-73).
- **Southeast Asia** depends on the years chosen. 2014-23 totals: recorded 30 billion, expected 53 (simulated 27-96, so inside, near the low end). 2011-23, which adds 2011-13: recorded 116, expected 68 (38-114, just outside). 1981-90 is also outside (9; 11-45).
- The published constant chance of a priced loss (version a) now gives far too little in total: 963-1,961 against 4,455. Use version b for levels.
- 12 small countries still have a mean loss given an event above GDP in some year (up to 6 times; largest recorded 3.5). None among the case countries or Southeast Asia (largest 15%).

## How far to trust the choice
- The model forms were picked after seeing the residuals; only the selection rule came first.
- Getting the skewed fits to converge took several tries: a skew limit (-0.5 or lower), chosen starting values, no random start jitter on those values, longer warm-up. Final fits: r_hat at most 1.01, no divergences. Shared starts make chain agreement a weaker check; solutions found elsewhere fitted far worse.

Files: `models.csv`, `totals.csv`, `comparisons.csv`, `calibration.csv`, `countries.csv`, `slopes.csv`, `chosen_*.csv`, `recent_totals.csv` (by period). Code: `experiments/main_spec/size_tail.py`, `tail_effects.py`; `experiments/scenarios/project.py --tail`.
