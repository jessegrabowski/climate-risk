# Loss curves for a future year (task 1 Dec b)

**Answer: the current damage model passes all three acceptance rules, so dollar figures are labelled calibrated in that sense only. The rules are weak and say nothing about long return periods: see "Not fit for fiscal use" before quoting a level.**

## Step 3: damage candidates against the rules
| Candidate | a: totals by period | b: 2014-23 totals, 7 areas | c: held-out loss sizes (below 10 / 50 / 90% points) | Held-out score 2011-23 | Verdict |
|---|---|---|---|---|---|
| i: current model, 1981 onwards | pass | pass | pass (8 / 48 / 92%) | -1920.9 | **pass, chosen** |
| ii: same, 1990 onwards | pass | **fail**: Southeast Asia 29.5 recorded, simulated 31.5-104.5 billion | pass (8 / 48 / 92%) | -1920.9 | fail |
| iii: ii + country spread | pass | **fail**: Southeast Asia 29.5, simulated 31.0-103.5 | pass (9 / 48 / 92%) | -1918.3 (+2.5, SE 3.3) | fail |

i and ii share their held-out fits, so they tie on c and the score. Candidate i's rule b ranges are very wide (billion US$, recorded against 89% of simulated 10-year totals): Laos 0.31 in 0-3.5; Nepal 1.20 in 0.01-2.6; Zambia 0 in 0-0.75; Burkina Faso 0.04 in 0-1.0; Costa Rica 0.24 in 0.01-4.3; Morocco 0.41 in 0-1.9; Southeast Asia 29.5 in 27.6-93.0 (barely inside). a and b are in-sample; only c is held out.

## Chosen models
- **Damage:** candidate i (skewed, size-dependent loss size; version b chance of a priced loss). Price base **confirmed: constant 2025 US$** (EM-DAT file of 28 Aug 2026: its CPI column is 100 in 2025, and adjusted equals nominal that year).
- **Counts:** ln GDP per capita **linear**. The square wins by more than 2 SE on LOO (3.8, SE 1.5 by country-year) but not on the 2011-23 forecast (2.3, SE 1.5 by country). The verdict depends on that choice of SE: by country-year on both, the square would stay; by country on both, linear. Counts do not enter the loss curves. The older scenario command still uses the square.

| Disasters, ratio to today, both effects | SSP2-4.5 2050: square → linear (89%) | SSP5-8.5 2090: square → linear (89%) |
|---|---|---|
| Laos | 1.20 → 1.21 (1.06-1.36) | 1.07 → 1.19 (0.91-1.60) |
| Nepal | 1.12 → 1.11 (1.01-1.20) | 1.04 → 1.08 (0.90-1.41) |
| Zambia | 1.48 → 1.46 (1.18-1.65) | 1.66 → 1.73 (1.31-2.16) |
| Burkina Faso | 1.65 → 1.59 (1.33-1.84) | 1.71 → 1.75 (0.99-2.69) |
| Costa Rica | 1.02 → 1.09 (0.96-1.23) | 0.78 → 1.00 (0.71-1.24) |
| Morocco | 1.05 → 1.07 (0.97-1.23) | 0.62 → 0.77 (0.61-0.96) |
| Southeast Asia | 1.06 → 1.06 (1.03-1.11) | 1.02 → 1.06 (0.97-1.22) |

## Curves, million 2025 US$: median (89% band); recording held at 2023
### Laos
| | Expected yearly | Once in 10 years | Once in 100 years | 100-year, % of GDP |
|---|---|---|---|---|
| today (2023) | 81 (34-184) | 69 (0-294) | 1,790 (804-3,850) | 6.5 (2.9-14.0) |
| SSP2 2030 | 135 (45-332) | 178 (5.5-690) | 2,810 (1,050-6,340) | 7.7 (2.9-17.3) |
| SSP2 2035 | 161 (56-398) | 238 (15-865) | 3,260 (1,270-7,180) | 7.1 (2.8-15.7) |
| SSP2 2040 | 187 (69-457) | 298 (23-1,020) | 3,750 (1,540-8,330) | 6.7 (2.8-14.9) |
| SSP2 2050 | 259 (100-599) | 470 (72-1,420) | 5,010 (2,180-10,700) | 6.2 (2.7-13.3) |
| SSP5 2030 | 127 (47-319) | 160 (5.3-625) | 2,690 (1,120-6,080) | 7.3 (3.0-16.6) |
| SSP5 2035 | 149 (59-364) | 202 (15-738) | 3,070 (1,340-6,830) | 6.5 (2.8-14.4) |
| SSP5 2040 | 193 (77-486) | 315 (36-1,080) | 3,920 (1,730-8,650) | 6.3 (2.8-14.0) |
| SSP5 2050 | 309 (118-876) | 591 (94-2,090) | 5,840 (2,490-14,500) | 5.8 (2.5-14.3) |

### Nepal
| | Expected yearly | Once in 10 years | Once in 100 years | 100-year, % of GDP |
|---|---|---|---|---|
| today (2023) | 59 (29-124) | 69 (10-201) | 1,240 (645-2,380) | 2.7 (1.4-5.2) |
| SSP2 2030 | 89 (40-204) | 136 (29-416) | 1,800 (868-3,760) | 2.8 (1.4-5.9) |
| SSP2 2035 | 108 (48-248) | 178 (43-519) | 2,140 (1,030-4,360) | 2.6 (1.3-5.3) |
| SSP2 2040 | 132 (59-310) | 237 (60-687) | 2,520 (1,220-5,240) | 2.5 (1.2-5.1) |
| SSP2 2050 | 194 (85-437) | 387 (108-1,030) | 3,490 (1,730-7,210) | 2.2 (1.1-4.6) |
| SSP5 2030 | 88 (40-195) | 130 (25-397) | 1,760 (870-3,530) | 2.8 (1.4-5.5) |
| SSP5 2035 | 115 (53-249) | 193 (47-548) | 2,230 (1,120-4,320) | 2.6 (1.3-5.0) |
| SSP5 2040 | 149 (69-322) | 268 (73-742) | 2,810 (1,420-5,480) | 2.3 (1.2-4.5) |
| SSP5 2050 | 264 (113-583) | 566 (169-1,440) | 4,570 (2,220-9,230) | 2.1 (1.0-4.3) |

### Zambia
| | Expected yearly | Once in 10 years | Once in 100 years | 100-year, % of GDP |
|---|---|---|---|---|
| today (2023) | 6.5 (1.5-23) | 0 (0-0) | 91 (0-547) | 0.2 (0.0-1.5) |
| SSP2 2030 | 10 (2.3-39) | 0 (0-0) | 178 (2.9-973) | 0.3 (0.0-1.9) |
| SSP2 2035 | 13 (2.9-53) | 0 (0-0) | 272 (12-1,310) | 0.4 (0.0-2.0) |
| SSP2 2040 | 18 (3.8-70) | 0 (0-0.4) | 374 (24-1,730) | 0.4 (0.0-2.0) |
| SSP2 2050 | 27 (5.6-109) | 0 (0-25) | 654 (64-2,690) | 0.5 (0.0-2.0) |
| SSP5 2030 | 10 (2.3-43) | 0 (0-0) | 188 (4.4-1,070) | 0.4 (0.0-2.0) |
| SSP5 2035 | 14 (3.3-60) | 0 (0-0) | 301 (14-1,520) | 0.4 (0.0-2.2) |
| SSP5 2040 | 20 (4.5-81) | 0 (0-4.9) | 441 (33-2,000) | 0.5 (0.0-2.1) |
| SSP5 2050 | 38 (8.8-155) | 0 (0-66) | 927 (115-3,670) | 0.5 (0.1-2.2) |

### Burkina Faso
| | Expected yearly | Once in 10 years | Once in 100 years | 100-year, % of GDP |
|---|---|---|---|---|
| today (2023) | 7.5 (2.3-25) | 0 (0-0) | 145 (21-595) | 0.6 (0.1-2.6) |
| SSP2 2030 | 15 (4.2-53) | 0 (0-14) | 338 (63-1,330) | 1.0 (0.2-3.9) |
| SSP2 2035 | 21 (5.8-74) | 0 (0-36) | 496 (104-1,790) | 1.0 (0.2-3.8) |
| SSP2 2040 | 28 (7.8-101) | 0 (0-69) | 667 (152-2,340) | 1.0 (0.2-3.7) |
| SSP2 2050 | 48 (15-187) | 0.9 (0-206) | 1,140 (327-4,190) | 1.0 (0.3-3.8) |
| SSP5 2030 | 16 (4.4-62) | 0 (0-18) | 362 (71-1,470) | 1.1 (0.2-4.3) |
| SSP5 2035 | 24 (6.2-91) | 0 (0-56) | 570 (118-2,160) | 1.2 (0.2-4.5) |
| SSP5 2040 | 34 (9.0-133) | 0 (0-130) | 810 (190-3,010) | 1.2 (0.3-4.4) |
| SSP5 2050 | 65 (15-304) | 9.0 (0-509) | 1,540 (343-6,060) | 1.1 (0.3-4.4) |

### Costa Rica
| | Expected yearly | Once in 10 years | Once in 100 years | 100-year, % of GDP |
|---|---|---|---|---|
| today (2023) | 100 (44-223) | 83 (0-326) | 2,230 (1,030-4,660) | 2.2 (1.0-4.6) |
| SSP2 2030 | 129 (53-291) | 134 (1.8-497) | 2,790 (1,230-5,980) | 2.2 (1.0-4.7) |
| SSP2 2035 | 148 (61-341) | 171 (9.2-599) | 3,180 (1,420-6,700) | 2.1 (1.0-4.5) |
| SSP2 2040 | 174 (69-415) | 224 (19-778) | 3,670 (1,610-7,890) | 2.1 (0.9-4.5) |
| SSP2 2050 | 213 (86-576) | 306 (32-1,170) | 4,400 (1,940-10,900) | 1.9 (0.8-4.8) |
| SSP5 2030 | 127 (55-307) | 127 (3.7-534) | 2,790 (1,280-6,130) | 2.2 (1.0-4.8) |
| SSP5 2035 | 151 (65-360) | 169 (9.1-646) | 3,230 (1,480-7,040) | 2.1 (1.0-4.6) |
| SSP5 2040 | 172 (71-424) | 213 (14-799) | 3,630 (1,620-8,280) | 1.9 (0.9-4.4) |
| SSP5 2050 | 221 (87-553) | 307 (27-1,120) | 4,560 (1,940-10,400) | 1.7 (0.7-3.9) |

### Morocco
| | Expected yearly | Once in 10 years | Once in 100 years | 100-year, % of GDP |
|---|---|---|---|---|
| today (2023) | 39 (15-101) | 0 (0-57) | 918 (330-2,320) | 0.5 (0.2-1.3) |
| SSP2 2030 | 46 (17-125) | 0 (0-83) | 1,060 (350-2,870) | 0.5 (0.2-1.3) |
| SSP2 2035 | 53 (20-147) | 0 (0-121) | 1,230 (424-3,320) | 0.5 (0.2-1.3) |
| SSP2 2040 | 59 (22-169) | 0.5 (0-157) | 1,380 (485-3,780) | 0.4 (0.2-1.2) |
| SSP2 2050 | 78 (30-222) | 8.6 (0-223) | 1,850 (706-4,890) | 0.4 (0.2-1.1) |
| SSP5 2030 | 48 (17-130) | 0 (0-88) | 1,110 (356-3,020) | 0.5 (0.2-1.4) |
| SSP5 2035 | 52 (18-146) | 0 (0-116) | 1,220 (390-3,280) | 0.5 (0.1-1.2) |
| SSP5 2040 | 60 (21-166) | 0 (0-131) | 1,420 (455-3,740) | 0.4 (0.1-1.1) |
| SSP5 2050 | 79 (27-221) | 4.9 (0-210) | 1,860 (615-4,950) | 0.3 (0.1-0.9) |

### Southeast Asia
| | Expected yearly | Once in 10 years | Once in 100 years | 100-year, % of GDP |
|---|---|---|---|---|
| today (2023) | 7,240 (5,050-11,000) | 16,300 (11,500-24,800) | 48,000 (33,000-72,700) | 1.2 (0.8-1.8) |
| SSP2 2030 | 10,500 (7,010-17,100) | 23,500 (15,700-38,000) | 67,200 (43,600-108,000) | 1.2 (0.8-1.9) |
| SSP2 2035 | 12,500 (8,120-20,600) | 27,800 (18,100-45,300) | 78,300 (49,600-130,000) | 1.2 (0.7-1.9) |
| SSP2 2040 | 14,200 (9,130-23,300) | 31,300 (20,200-50,700) | 87,500 (55,200-144,000) | 1.1 (0.7-1.8) |
| SSP2 2050 | 17,500 (11,200-29,600) | 38,400 (24,400-64,800) | 107,000 (66,600-182,000) | 1.0 (0.6-1.7) |
| SSP5 2030 | 10,400 (6,890-16,100) | 23,100 (15,500-35,600) | 65,800 (43,700-103,000) | 1.2 (0.8-1.8) |
| SSP5 2035 | 12,800 (8,280-20,300) | 28,600 (18,400-44,900) | 79,400 (51,500-129,000) | 1.1 (0.7-1.8) |
| SSP5 2040 | 15,600 (9,940-25,800) | 34,400 (22,100-56,700) | 95,200 (61,200-163,000) | 1.1 (0.7-1.8) |
| SSP5 2050 | 21,100 (12,900-36,600) | 46,100 (28,200-78,900) | 125,000 (77,300-219,000) | 1.0 (0.6-1.7) |

## Back-test: fits on 1990-2010, years 2011-23, times the recorded loss exceeded the level
| | 2-year (any loss where the level is 0) | 5-year | 10-year |
|---|---|---|---|
| Laos | 5 of 13 (expected 3.3*) | 3 of 13 (expected 2.6) | 2 of 13 (expected 1.3) |
| Nepal | 6 of 13 (expected 4.1*) | 5 of 13 (expected 2.6) | 3 of 13 (expected 1.3) |
| Zambia | 0 of 13 (expected 1.0*) | 0 of 13 (expected 1.0*) | 0 of 13 (expected 1.0*) |
| Burkina Faso | 1 of 13 (expected 1.3*) | 1 of 13 (expected 1.3*) | 1 of 13 (expected 1.3*) |
| Costa Rica | 1 of 13 (expected 5.6*) | 1 of 13 (expected 2.6) | 0 of 13 (expected 1.3) |
| Morocco | 1 of 13 (expected 3.3*) | 1 of 13 (expected 2.6) | 1 of 13 (expected 1.3) |
| Southeast Asia | 4 of 13 (expected 6.5) | 2 of 13 (expected 2.6) | 2 of 13 (expected 1.3) |

\* In some or all years the level is 0 (a loss is rarer than the return period); expected is then the model's chance of any loss. Costa Rica's 2-year row is below expectation (p = 0.015); no other row is clearly off, but 13 years can detect only large errors. **Return periods above 10 years cannot be tested on 13 years.**

## Not fit for fiscal use
- **Not a fiscal cost:** priced losses as EM-DAT records them, storms, floods and wet mass movements only; no government share, unrecorded or unpriced damage, drought or earthquakes.
- **Level today** (expected yearly, median, against the 2014-23 recorded mean, million US$): Laos 81 vs 31; Nepal 59 vs 120; Zambia 6.5 vs 0; Burkina Faso 7.5 vs 4.2; Costa Rica 100 vs 24; Morocco 39 vs 41; Southeast Asia 7,200 vs 2,950. Ten years is a short, heavy-tailed sample, but errors of 2-4 times are not ruled out.
- **100- and 200-year losses** rest on the assumed tail shape; nothing here tests them.
- **"Today" is not today's climate:** it uses 1981-2023 weather, the future uses a 20-year window. Of Laos's 1.75x rise in expected loss to SSP2 2030, income and population alone give 1.26x and weather alone 1.40x (Southeast Asia 1.45x: 1.25x, 1.16x).
- **Bands too narrow:** they hold model-fit and climate-model spread only; not model choice, SSP population or income, storm-frequency spread, or weather beyond the shifted 1981-2023 years. River flow is held as observed.
- The median of the per-draw curves sits below the level of the pooled distribution (column `predictive_usd2025`), by 17% in the middle row (7-45% for four rows in five; far more where losses are rare). Bands are equal-tailed; the 1 Dec tables used highest-density ranges (same medians).

## Method and files
- Climate: window Y-9 to Y+10 per CMIP6 model (after 2090 held at 2081-2100 and flagged); 2041-60 and 2081-2100 reproduce the earlier warming and rain values. CLIMADA's own Knutson function covers RCP 2.6, 4.5, 6.0, 8.5 in 5-year steps and has no SSP3-7.0, so as before the Knutson change is applied per degree to the window's median warming.
- GDP of year: 2023 World Bank GDP (constant 2015 US$) x SSP growth x 1.358 (US prices 2015 → 2025).
- All years, SSPs 1, 2, 3, 5 and seven return periods: `curves.csv`. Command: `pixi run run-country <ISO3|sea> --year <Y> --ssp <1|2|3|5>`.
- Frozen fits: `data/idata/_frozen_climate-module-v1/` (34 files, verified); hashes in `frozen_fit_hashes.txt`.
- **Drought rain indices for any year:** built (20 models, 2015-2100; not used by the loss curves). They reproduce the earlier 2041-60 and 2081-2100 values when computed in the same year blocks. A single run over all years differed in 0.5% of country-model rows for the 3-month index (up to 1.2 units, mostly a few models): the earlier index code is sensitive to where its series starts, probably rounding of near-zero rain in dry cells. Not fixed; the earlier values there are no more reliable.
