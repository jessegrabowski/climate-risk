# Prior predictive checks and model recovery, 2 Dec (b)

Sampler settings as in the main fits throughout (no change); softplus link. All fits in memory only, summaries in `results/2026-12-02b-prior-recovery/`. No frozen or main-spec `.nc` touched. Nothing pushed.

## Step 1: prior predictive (1000 draws, real covariates)

| Check | Rule | Counts | Damage |
|---|---|---|---|
| Recorded value inside central 99% | all statistics | pass | **fail** (median loss, smallest yearly total) |
| Draws above 10x largest record (counts) | < 5% | pass (0.2%) | n/a |
| Draws with a loss above GDP (damage) | < 5% | n/a | **fail** (19.8%) |

Damage prior puts the log-loss location near 0 to 3, the data sit near 12. The fitted model itself puts all of its posterior draws above GDP somewhere (the data hold about five such country-years), so the fixed 5% rule cannot be met by any model that fits. Proposed, not applied: location ~ N(12, 3) (or N(12, 1.5) with tighter scale, slopes, sigma, spread slope). It fixes the size statistics; 92 to 97% of draws still exceed GDP somewhere. Suggest judging by the share of country-years above GDP (recorded 0.066%, inside all ranges).

## Step 2: damage-size recovery (20 posterior sets, 89% interval)

Rule: coverage 75 to 100%, mean bias at most half the mean posterior SD. **Fails.** 4 of 13 parameters pass both.

| Parameter | Coverage | Bias / half SD | Pass |
|---|---|---|---|
| country_effect_loc | 30% | 4.7 | fail |
| sigma | 15% | 5.4 | fail |
| skew | 30% | 3.8 | fail |
| spread_slope | 50% | 2.7 | fail |
| year_effect_sd | 80% | 2.0 | fail |
| country_effect_scale | 85% | 1.5 | fail |
| beta population | 80% | 1.9 | fail |
| beta density, tc_rain_log | 95% | 1.1 | fail (bias) |
| beta gdp_pc, rx5day, tc_share, q_annual | 80 to 90% | 0.4 to 0.8 | pass |

Divergences: 2 in one of 20 fits; max r_hat 1.016. Random starts (5 datasets): same coverage, bias and width as the main starts, chains agree on skew and location. So the misses are not starting-point or multimodality problems.

What it means: location, sigma and skew trade off against each other (location too low by 0.9, sigma too low by 0.45, skew too high by 0.5, a consistent direction); the hazard slopes are recovered. Hazard-slope results stand; the absolute level and tail shape of loss sizes are only weakly identified from this data, consistent with the need for hand-chosen starts. Not recovered: the chance (logistic) part of the damage model.

## Step 3: count-model recovery (20 posterior sets)

**Fails.** 6 of 12 parameters pass both.

| Parameter | Coverage | Bias / half SD | Pass |
|---|---|---|---|
| beta tc_rain_log | 40% | 4.1 | fail |
| country_effect_scale | 50% | 3.4 | fail |
| alpha | 60% | 2.6 | fail (low by 1.7 on truth about 12; prior Gamma(2,1) pulls down) |
| psi | 90% | 2.2 | fail (bias tiny, 0.004) |
| beta density, population | 70% | 2.0, 1.6 | fail |
| country_effect_loc, year_effect_sd, beta gdp_pc, rx5day, tc_share, q_annual | 80 to 100% | 0.1 to 0.5 | pass |

Divergences 0; max r_hat 1.01.

Targeted scenarios (5 datasets each):

| Scenario | Result | Verdict |
|---|---|---|
| Null hazards (slopes 0) | rx5day, tc_share, q_annual cover 0 (80 to 100%); tc_rain_log covers 0 in 40% with bias +0.11 (2 SD) | partial: tc_rain_log picks up a false positive |
| Smooth CO2-shaped trend, no year effect in truth | hazards rx5day, tc_share recovered (100%); year effect covers the true path in 47 to 100% of years; tc_rain_log again +0.11 | partial |
| No year effect | year_effect_sd shrinks to 0.02 (upper 89% below 0.065, against 0.23 in data); rx5day, tc_share recovered; tc_rain_log (20%) and q_annual (bias 1.2 half SD) not; 8 to 24 divergences in each fit | partial |

What it means: the hazards that drive the curves (rx5day, tc_share) are recovered in every scenario. tc_rain_log is biased upward by about 0.11 even when its true slope is zero, so its fitted slope should be read with that offset. Country-effect scale, alpha, population and density are poorly recovered, as are overdispersion levels. I did not diagnose why tc_rain_log is biased.

## Step 4: simulation-based calibration

Not run: steps 1 to 3 do not pass.

## Fits

60 fits, 7 with divergences (62 in the no-year-effect fits, 3 elsewhere), max r_hat 1.016.
