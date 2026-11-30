# Robustness: CHIRPS v3 and Costa Rica (queue Q7)

## (a) CHIRPS v3: reachable, but far too slow to rebuild. Not rebuilt; A4 not rerun.
30 Nov 2026, about 21:20: the UCSB server answered, but a daily file (14 MB) took 127 s and a partial yearly file came at under 0.1 MB/s. The 1981-2023 yearly files are about 3.7 GB each, some 160 GB: about 2-3 weeks at that speed. The ERA5 against CHIRPS v2.0 comparison of 24 Nov (rain slope 0.40 against 0.22) stands.

## (b) Costa Rica
**Answer: mainly its record fell while the model expects a rise. EM-DAT lists 18 events in 2001-2010 and 9 in the 13 years 2011-2023. Fitted on 1990-2010 (1.4 a year), the model predicts 23 (1.8 a year). The data used here cannot say why the record fell.**

| Years | 1981-85 | 86-90 | 91-95 | 96-2000 | 01-05 | 06-10 | 11-15 | 16-20 | 21-23 |
|---|---|---|---|---|---|---|---|---|---|
| Recorded | 0 | 2 | 6 | 6 | 10 | 8 | 3 | 4 | 2 |
| Fitted, all years | 1.2 | 2.6 | 2.3 | 4.8 | 7.2 | 7.4 | 3.8 | 7.4 | 4.2 |
| Panama, Nicaragua, Honduras, Guatemala, El Salvador | 7 | 17 | 20 | 31 | 41 | 53 | 27 | 45 | 21 |

- **Gap in the forecast:** 23 predicted against 9. Repeating the 1990-2010 rate would give about 19, so roughly 10 of the 14 is the fall in the record and 4 is the model's rise.
- **What pushes the prediction up** (expected total when put back to 1990-2010): the shared year effect at its earlier average, 20; population and density, 20; hazards, 22; GDP per capita works slightly the other way (23). No single term explains the gap.
- **Covariates:** weather measures differ little between the periods.
- **Country effect:** above average (rank 47 of 196 in the all-years fit). One constant per country cannot follow a rise and fall particular to that country.
- **How unusual:** of 189 countries, 20 recorded fewer events in 2011-2023 than the 89% range and 11 more (about 21 outside would be expected in all). Costa Rica is one of the 20 and ranks 29th from the most over-predicted. Too many countries fall outside, so ranges are somewhat too narrow for country totals.

**Not tested:** changes in how Costa Rica's disasters are entered in EM-DAT, fewer events passing its thresholds, or reduced harm from preparedness. A check against the national disaster inventory would separate these.

Files: `record_by_block.csv`, `fit_by_block.csv`, `covariates_by_period.csv`, `contributions.csv`, `what_if.csv`, `countries_outside_range.csv`. Code: `experiments/main_spec/costa_rica.py`.
