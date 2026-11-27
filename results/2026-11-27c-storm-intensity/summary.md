# Does storm intensity explain part of the "recording" rise? (addendum 27 Nov c)

**Answer: very little. Wind strength and rainfall account for about 6% of the rise at most in the central estimates (3% with country effects). Of the 1.89-fold rise, about 1.87-fold remains.**

## 1. Recording model with and without intensity
Added per country-year: share of exposed people under at least 33 m/s (64 knots), and `rx5day` relative to the country's own years. Same 1,413 country-years (3,677 physical storms, 1,624 recorded). Change in listed storms per physical storm, 2015-23 divided by 1981-89 (median, 89% interval):

| | As specified | With country effects |
|---|---|---|
| Without intensity | 1.89 (1.64 to 2.14) | 1.75 (1.49 to 2.01) |
| With intensity (what remains) | 1.87 (1.63 to 2.12) | 1.78 (1.53 to 2.05) |
| Part the intensity shift accounts for, as a factor | 1.04 (1.02 to 1.06) | 1.02 (1.00 to 1.04) |
| Same, as a share of the rise (log scale) | 6% (2 to 9) | 3% (0 to 7) |
| Storm change / earthquake change, without | 1.68 (1.20 to 2.09) | 1.62 (1.22 to 2.03) |
| Storm change / earthquake change, with | 1.66 (1.22 to 2.10) | 1.66 (1.24 to 2.07) |

- The two ways of measuring differ a little: other slopes (income, exposure) shift when intensity is added. With country effects the remaining trend even edges up.
- **Intensity does matter for listing:** 10 points more of the exposed people under 33 m/s goes with 12% more listed storms per physical storm (9 to 15); one standard deviation more `rx5day` with 10% (5 to 14), or 6% (2 to 10) with country effects. Prediction improves (LOO +30 ± 7; +20 ± 5).
- It explains little of the trend because it changed little: the 33 m/s share went from 7.2% to 6.5%, while `rx5day` rose from -0.11 to 0.38.

## 2. Physical storms over time (storms reaching 17.5 m/s over a populated cell; 89% intervals)
| Years | Storms per year | Mean strongest wind (m/s) | Share reaching 33 m/s | `rx5day` where they hit (mm; z) |
|---|---|---|---|---|
| 1981-89 | 53 | 32.6 (31.5-33.7) | 38% (35-42) | 161; 0.00 |
| 1990-99 | 54 | 32.9 (32.6-33.2) | 41% (39-44) | 165; 0.26 |
| 2000-09 | 51 | 33.5 (32.2-34.7) | 41% (37-45) | 160; 0.16 |
| 2010-19 | 52 | 32.3 (31.6-33.1) | 37% (35-40) | 161; 0.28 |
| 2020-25 | 56 | 31.6 (30.8-32.6) | 36% (33-38) | 164; 0.58 |
| Trend per decade | 0.0 (-1.2 to 1.1) | -0.16 (-0.48 to 0.17) | -0.7 points (-1.8 to 0.3) | 0.1 mm (-1.7 to 1.9); +0.11 (0.04 to 0.18) |

## Limits
- **"Upper bound" holds only if nothing unmeasured pushed the other way.** If harm per storm fell through better buildings or warnings (part 3 found fewer deadly storms), recording could have risen by more than 1.87.
- Rainfall is the country's wettest 5 days of the year, not rain during the storm. Storm surge, duration and slow movement are not measured.
- Wind records come from IBTrACS; measurement methods changed over the decades, which this does not correct.
- Intensity is averaged over a country-year, since recorded storms are not matched one by one.
- Up to 4 divergences per fit; largest r_hat 1.004. Priors as in part 2; slopes for the new terms Normal(0, 1).

Files: `changes.csv`, `slopes.csv`, `models.csv`, `loo.csv`, `intensity_by_period.csv`, `storms_by_decade.csv`, `storm_trends.csv`. Code: `experiments/tropical_cyclones/storm_winds.py`, `experiments/recording_anchor/intensity.py`.
