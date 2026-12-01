# Climate module notes (branch `Jan-experiment-climate-module`)

## State
- Identification tests (see `tasks/2026-11-21-climate-identification-tests.md`) are run; results in
  `results/2026-11-21-identification/summary.md`. Code: `climate_risk/models/identification.py`,
  `experiments/identification/`, tests in `tests/models/test_identification.py`.
- Published Stage 2 is untouched. Panel columns are unchanged (checked with `verify_panel_unchanged.py`).

## Findings
- Verdict: mixed. `co2` is not shown to be identified once a year effect is in.
- With one shared year effect and a geophysical control (Test 2, fits 2b and 2c) hydro `co2` is positive with an
  interval off 0, and differs from geophysical by 0.45 (0.35 to 0.55). With separate year effects (2d) the classes do
  not differ (-0.05, -0.89 to 0.75). LOO prefers 2d over 2b by 7.4, dse 5.3: not decisive.
- Geophysical events get a `co2` slope of about 0.5, though they have no climate pathway.
- Tests 3 (high impact) and 4 (post-2000) fail the decision rule; no time driver improves LOO over dropping `co2`.
- Covariate audit: only `precip_deviation` varies by country, and it has no trend.

## Open questions
- Is the shared-year-effect assumption credible, i.e. does reporting drift move hydro and geophysical counts equally?
- Is Test 3's negative plain `co2` coefficient falling deaths per event over time?
- Next phase if `co2` is dropped: country-level anomaly covariates and a scenario hook (see issue 218).

## 2026-11-24 — global covariates (Jan-experiment-climate-module)
- Built global yearly covariate grids 1981-2025 (ERA5 daily rx5day/total/anomaly, ERA5-Land soil moisture/temperature/PET, CHIRPS v2.0 IRI 0.25 deg, RONI) and country and admin-1 year tables
  (`data/processed/covariates/global_country_year.parquet`, mean/max/popmean). Details and caveats: `results/2026-11-23-global-covariates/summary.md`.
- GloFAS v5.0 global (q_annual_max, q_days_over_rp5) is still running, about 4 days; then re-run `global_country_year.py` and `finalize_global.py`.
- Point table not built: synthetic non-disaster points no longer exist in the repo; extractor `point_extract.py` is ready.
- CHIRPS is v2.0 as a stand-in, not v3.

## 2026-11-24 (later) — hazard covariates in the frequency model, and the resampler
- `climate_risk/data/resample.py` (`atom_year_table`): yearly global grids onto any shapes (10 km lattice cells or GADM units), area-weighted and population-weighted means. On the Laos 10 km lattice the area-weighted mean reproduces the LAO country row to 0.014% (limit 1%). ADM2 tables built for LAO, NPL, CRI, ZMB, MAR, BFA (`data/processed/covariates/adm2_year_<ISO>.parquet`, not in git). The `sea` region config exists (`climate_risk/config/regions/sea.toml`).
- Frequency model with within-country z-scored hazard covariates in place of `co2`: `experiments/hazard_frequency/`, results in `results/2026-11-24-hazard-frequency/summary.md`. rx5day slope 0.36 (89% interval 0.31 to 0.41); LOO gain over the matching base 124 to 138 (dse about 17) on hydro, 0.09 (dse 3.2) on the geophysical placebo. Regional RONI slopes are not reliable (placebo has 5 divergences). H4 (GloFAS) still to add.
- The synthetic points stay retired (`global_points.parquet` dropped from the plan); `point_extract.py` kept, not built on.
- Fixed 13 mypy errors in the 01d2487 data modules (types only, one `cdsapi` stub override in `pyproject.toml`). Before this `pixi run typecheck` did not pass.
- GloFAS download now runs as two workers (ascending and descending, with claim files); the per-country ERA5 jobs were cancelled.

## 2026-11-26 — rx5day robustness, CMIP6 link, space-time areal model (task 24b)
- Robustness (`results/2026-11-24-rx5day-robustness/summary.md`): rx5day slope 0.36 holds with country trends (0.35) and detrending (0.34); next year's rx5day -0.01; CHIRPS 0.22 against ERA5 0.40 (area means, same rows); geophysical placebo -0.11 survives, no predictive gain.
- CMIP6 (`results/2026-11-24-cmip6-rx5day/summary.md`): country changes in annual rx5day, 27 models, and illustrative rate multipliers exp(0.36 x dz). Large dz (3 or more) is extrapolation.
- Space-time areal model (`results/2026-11-24-spatial-hazard/summary.md`): notebook 12's Laos river slope reproduces (-1.01). On ADM2 x year, Southeast Asia: rx5day slope 0.22 (0.17 to 0.27), LOO +18 (dse 6) over the same model without it. River slope differs in sign from the notebook; unexplained.
- The robustness script holds one saved fit in memory at a time; holding all of them ran this 12 GB WSL machine out of memory.
- GloFAS downloads: `experiments/covariates/glofas_workers.sh` restarts the two workers after a reboot; `glofas_fetch_finished.py` collects requests that finished while no worker was waiting. H4 still to do.

## 2026-11-26 — non-linearity, cyclones, reporting model (parts 1, 2 and 4)
- rx5day response (`results/2026-11-26-rx5day-nonlinear/`): no flattening shown by LOO; linear and piecewise reported side by side. The 24 Nov CMIP6 multipliers used a log link but the model link is softplus; rebuilt.
- Cyclone wind exposure (`results/2026-11-26-tc-exposure/`): share of people at 34 knots or more predicts storm counts (LOO +112, dse 15), not flood counts. Wind fields are built in the separate `climada_env`.
- Reporting model with global temperature (`results/2026-11-26-reporting-model/`): FAIL. Passes on all years, fails on 1990 onward (geophysical temperature slope more than a third of hydro). Predicts worse than the year-effect model (by 21 to 31, dse 8 to 12). HadCRUT5 is the main series; Test 1's series is ocean heat content, run as a check in 4a only.
- Spatial model with field and offsets (`results/2026-11-26-spatial-hazard-v2/`, part 3): rx5day slope 0.21, LOO +333 (dse 30) over M2; river slope stays positive (0.30); geophysical placebo rx5day slope -0.19, interval excludes 0. Joint flood/storm model: cyclone share matters for storms (0.46), not clearly floods. Reruns with finer fields (c=1.5 for M4; flood-only with c=1.2, m=100) leave the slopes unchanged.

## 2026-11-27 — placebo check, damage hazards, cyclone scoping, storm-anchored reporting
- Placebo (`results/2026-11-27-placebo/`): dry mass movements (33 of 1,243 events) do not explain the negative rx5day slope on geophysical counts; unchanged without them (-0.12 country, -0.19 district). Cause not found.
- Damage (`results/2026-11-27-damage-hazard/`): rx5day (0.56) and cyclone share (0.41) improve LOO by 100 (dse 15). Slopes come only from the 1,667 priced country-years: the published hurdle model has a constant chance of a positive loss and fills unpriced events with 0. The `damage.py` comment saying the data arrive as 0 is stale.
- Cyclone scenarios (`results/2026-11-27-tc-scenarios/scoping.md`): CLIMADA `apply_climate_scenario_knu` rescales storm frequencies (RCPs); nothing built.
- Storm-anchored reporting (`results/2026-11-27-reporting-anchor/`): FAIL. With the detection level from storms, the geophysical temperature slope turns negative (-0.18 to -0.23) on all years and 1990+. `storm_cells.py` saves per-storm reach (the earlier wind files keep yearly maxima only).

## 2026-11-27 (b) — recording rates per hazard from physical anchors
- Earthquake anchor (`results/2026-11-27b-earthquake-anchor/`): `climate_risk/data/usgs.py` (ComCat M6+, 70 km). EM-DAT lists 332 of 882 quake-country cases with 100,000 people within 50 km; the rule misses 50 EM-DAT quakes with 100+ deaths.
- Recording curves (`results/2026-11-27b-recording-curves/`): storm detection 1.9x from 1981-89 to 2015-23, matched earthquakes 1.1x (0.9-1.4). Counting earthquakes as all EM-DAT quakes gives 1.6x and the difference from storms disappears. LOO cannot separate shared from separate curves.
- High-impact (`results/2026-11-27b-high-impact/`): 100+ death storms per physical storm fell (0.66x), so the death-based split gives storm reporting 2.9x; likely overstated if warnings cut deaths. Assumption unsourced.
- Emulator (`results/2026-11-27b-emulator/`): warming to country multipliers, 199 countries. Middle country at 2 C: events 1.04, priced loss 1.10; 4 C: 1.11, 1.32. Rain-per-degree fit explains little in many countries (median R2 0.18). Damage multipliers above 2 (28 countries at 4 C) are out of range. Part 4 waits for GloFAS.

## 2026-11-27 (c) — storm intensity and the storm recording trend
- `results/2026-11-27c-storm-intensity/`: wind (share of exposed people under 33 m/s) and rx5day account for about 6% of the log rise in listed storms per physical storm (3% with country effects); 1.87x of 1.89x remains. Both terms predict listing (LOO +30, dse 7). Physical storm counts and winds show no clear trend; rx5day where storms hit rose in within-country z, not in mm.

## 2026-11-28 — EM-DAT's record of droughts, heat and wildfires
- `results/2026-11-28-climatological-inventory/` (counts only): drought 645 events, heat wave 353, wildfire 480, cold wave 289 (1981-2025). Heat is 61% European and jumps in 2022-25 (31-34 European countries entered per year); cold waves nearly stop after 2019; the United States has 21% of wildfires. Only 3% of droughts have both start and end day. None reads as a physical frequency; drought could carry a rough occurrence model.

## 2026-11-28 — Clausius-Clapeyron check of CMIP6 rx5day
- `results/2026-11-28-cc-check/`: middle country 3.0% per degree of local warming; 34 of 202 countries within 5-9%, 6 above, 162 below 5 (29 falling). Local warming explains less than global warming (median R2 0.14 against 0.18), so switching the emulator to local temperature would not help.

## 2026-11-28 (c) — storm intensity from outside EM-DAT
- `results/2026-11-28c-storm-intensity-v2/`: satellite wind (ADT-HURSAT 1978-2024), rain along the track, GTSM surge, hours and speed. Of a 1.88x rise in listed storms per physical storm, 1.61x (1.40-1.83) remains; 1.58x with country effects. Share going with the measures 15% (wind, rain and surge alone 7%). Storm/earthquake change 1.68 to 1.44. Surge has no slope; duration has a negative one at a given rain total.
- New loaders `climate_risk/data/adt_hursat.py`, `gtsm.py`. 2024 ADT files carry provisional storm IDs, so those are matched by path. Run order: `experiments/storm_intensity_v2/` download.py, cases.py, storm_rain.py, measures.py, then `experiments/recording_anchor/intensity_v2.py`.

## 2026-11-28 (d) — four tests before the flood test
- Forecast test (`results/2026-11-28d-forecast-test/`): fit 1990-2010, predict 2011-2023. rx5day (+68) and rx5day plus cyclone share (+100) beat no climate terms; the published CO2 set does not (+8).
- Earthquake rules (`results/2026-11-28d-earthquake-sensitivity/`): storm/earthquake recording ratio 1.44, 1.44, 1.61 under three rules; 1.17 (0.78-1.65) at 100 km and 1 million people.
- Drought (`results/2026-11-28d-drought/`): this year's SPI-3, SPI-12 and soil moisture 1 sd drier go with 2.07 times (1.92-2.21) the chance of a recorded drought start; LOO +138 (dse 18). Earthquake placebo gains nothing, though the three together give 1.07 (1.01-1.14) with population weights. `hazards.py` reads one latitude strip at a time: global soil moisture does not fit in memory.
- Flood pipeline (`results/2026-11-28d-flood-pipeline/`): on all 46 river-flow years, 106,244 physical events; EM-DAT floods matched 56% against 43% with dates moved a year, so match by place next. Some chained events are very long (longest 1,919 days). It needs the raw daily GloFAS files, so keep them.

## 2026-11-28 (e) — floods matched by place
- `results/2026-11-28e-flood-place-matching/`: with EM-DAT units (3,560 floods, nearly all from 2000), 32% matched by place and date against 17% with dates moved (gap 15, 13-17) and a gap of 11 (9-13) against swapped units. Date only on the same floods: 56% against 43%. Country-only floods (2,030): 56% against 44%.
- `experiments/flood_pipeline/place_match.py`, after `run.py`.

## 2026-11-30 (Q2) — flood recording curve and temperature without a year effect
- `results/2026-11-30-flood-recording/`: floods listed per physical flood rose 1.96x (place rule) or 3.33x (date rule), storms 1.75x, earthquakes 1.06x. The place rule changes around 2000, when EM-DAT starts naming districts.
- `results/2026-11-30-anchored-temperature/`: no usable temperature signal (place: hydro slope near zero, fail; date: negative). Physical flood and storm counts show no GMST trend that can be told from zero.
- Run order: `flood_pipeline/run.py`, `place_match.py`, `recording_anchor/flood_curves.py`, `reporting_anchor/anchored.py`, `physical_trends.py`.

## 2026-11-30 (Q3) — river flow in the frequency model
- `results/2026-11-30-river-discharge/`: adding the population-weighted largest daily flow to A0 gains 21 (SE 6) on hydro counts; days above the 5-year level gain 9 (4) and add nothing beside it; placebo gains nothing. Q4 takes the largest flow.
- The flood-day maps now leave pixels without a 5-year level empty (they held 0 before).
- `experiments/hazard_frequency/river.py`.

## 2026-11-30 (Q4) — main specification
- `results/2026-11-30-main-spec/spec.md` fixes one model for counts and damages: wettest 5 days, cyclone share, storm-track rain, largest river flow, country and year effects. Code `experiments/main_spec/` (`spec.py`, `fits.py`, `forecast.py`).
- Gain over published: 310 (31) counts, 114 (16) damages; held-out 2011-2023 better than every earlier list; geophysical placebo clean.

## 2026-11-30 (Q5) — unpriced disasters in the damage model
- `results/2026-11-30-unpriced-damage/`: a hazard-driven chance of a priced loss beats the single published chance (LOO +1413, held-out +388), but expected totals are about 3.5x the recorded ones (heavy log-normal tail). Dollar levels are not reliable; the size tail needs work.
- Run order: `main_spec/fits.py`, `unpriced.py`, `calibration.py`.

## 2026-11-30 (Q6) — scenarios
- `results/2026-11-30-scenarios/`: counts rise about 4-7% at 2 C and 11-20% at 4 C in LAO, NPL, ZMB, BFA, fall in MAR; loss ratios several times larger and very uncertain. Use ratios, not dollar levels.
- New: `climate_risk/data/cmip6_pr.py`; `spi` takes a reference period; CMIP6 monthly rain in `data/raw/covariates/cmip6_pr/`.
- Run order: `scenarios/download_pr.py`, `pr_spi.py`, `drought_rain.py`, `project.py` (needs `main_spec` fits).

## 2026-11-30 (Q7) — robustness
- CHIRPS v3 server reachable but at about 0.1 MB/s: v3 rebuild (about 160 GB) not started, A4 not rerun.
- `results/2026-11-30-costa-rica/`: over-prediction is mainly a fall in the record (18 events 2001-10, 9 in 2011-23) against a model rise from the shared year effect and population. Cause of the fall not tested. `experiments/main_spec/costa_rica.py`.

## 2026-11-30b — very large losses
- `results/2026-11-30-large-losses/`: skew-normal ln(loss) with a spread that falls with predicted size. Expected 1981-2023 total about 4,600 billion US$ against 4,455 recorded (old model about 15,600); LOO +87 (12). Still off for the 1980s, some countries and short periods.
- Scenario loss levels with it: `results/2026-11-30-large-losses/scenarios/` (use these, with chance version b); counts and drought unchanged.
- `pm.SkewNormal` logp is -inf a few spreads out on the thin side, hence a custom log density. Skewed fits need the skew bounded at -0.5, given starts and no start jitter on those; without that single chains stick.
- Run order: `main_spec/fits.py`, `unpriced.py`, `forecast.py`, `size_tail.py`, `tail_effects.py`, then `scenarios/project.py --tail`.


## 2026-12-01 — freeze and package
- Tag `climate-module-v1` (local) on `6898292`. `pixi run run-country <ISO3|sea>` writes today, scenario ratios, return periods and `run.json` to `results/runs/` (ignored by git); reproduces the 1 Dec Laos rows. `results/2026-12-01-freeze/summary.md`.
- Code: `experiments/scenarios/run_country.py`, `file_log.py` (inotify list of files read; Linux only); `project.py` now has `project()` for chosen countries.
- The fits in `data/idata/` are not in git and not backed up by the tag.

## 2026-12-01 — population and income paths
- `results/2026-12-01-ssp-exposure/summary.md`: SSP 3.2 growth applied to 2023 values. Priced losses rise mostly through income; the GDP square term lowers counts past about US$2,760 per head (weakly determined).
- February paper not rerun: its saved fits and forecast files are not in the repo. Its Laos path was read off its figure.
- Download `data/raw/ssp/` by hand from the URL in `ssp_paths.py`; then `scenarios/economy.py`, `february_compare.py` (need `project.py --tail` output).
- The CMIP6 temperature series cover only 1995-2014, 2041-60, 2081-2100; crossing years are interpolated.

## 2026-12-01 (b) — loss curves for a future year
- `results/2026-12-01b-fiscal-curves/summary.md`. `pixi run run-country <ISO3|sea> --year <Y> --ssp <1|2|3|5>` writes `curve.csv`, `curve.png`, `run.json`.
- Damage candidate i (frozen fits) passes the three rules; 1990-onward variants fail on Southeast Asia's 10-year total. Rules are weak; levels differ from recent records by up to about 4 times; long return periods untested.
- Count model: linear ln GDP per capita by the step 2 rule (depends on how the SE is counted); older scenario code still uses the square.
- Loss prices are constant 2025 US$ (EM-DAT CPI column).
- Run order: `fiscal/download_years.py`, `climate_years.py rain|warming|drought`, `fits.py`, `evaluate.py counts|damage`, `backtest.py`, `all_curves.py`.
- Frozen copy of the earlier fits: `data/idata/_frozen_climate-module-v1/`.
