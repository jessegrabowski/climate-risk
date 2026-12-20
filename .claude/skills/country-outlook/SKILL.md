---
name: country-outlook
description: >-
  Build the "<Country>: disaster outlook to 2055" page for any country and add it to the Country Disaster
  Outlook artifact. Use whenever the user gives a country name or ISO code and asks for its outlook, disaster
  outlook, country pack, or to "add <country> to the artifact". Runs the damage, deaths and people-affected
  models under the three warming cases (lower, central, higher; SSP2 economy), splits the drivers, adds the
  drought-occurrence forecast, exports the page data and publishes it to the artifact. Not for single-model questions or for the older
  damage-only runs.
---

# Country disaster outlook

The user gives a country name. You produce one JSON file for the artifact and publish it. Work from the repo
root; use `pixi run`, never bare python. Everything lives in `experiments/`; outputs in `results/`.

## 0. Before you start

- Resolve the name to an ISO 3 code (`IND`, `VNM`, `LAO`, `NPL`, `MAR`...). If the name is ambiguous, ask.
- Check the country is usable. It needs a row in the people panel (`experiments/people/people_model.load_panel()`,
  column `ISO`). Print the number of years with a recorded value for `Total_Damage_Adjusted_hydro`,
  `deaths_hydro` and `affected_hydro`. If a series has fewer than about 5 such years, say so to the user before running:
  the fit will be mostly the cross-country average and the page will flag it. Do not stop; the user decides.
- Tell the user the run is long (not timed yet; the four-country run took a good while, drivers included) and
  that it uses EM-DAT, so the output stays private. Ask before starting if the user has not already said go.

## 1. Run the model

```bash
pixi run python experiments/multi/export_json.py ISO
```

This calls `pack.ensure`, which runs what is missing: `country_series.py ISO` (graphs, yearly record against
model, forward years, return-period curves for each series and each of the three cases) and
`experiments/drivers/decompose.py ISO [deaths|affected]` (population, income, rain, cyclones split). It then writes
`results/2026-12-08-artifact/data/<iso>.json`. Run it in the background and wait for the exit notice; do not poll.

The three cases are fixed: lower / central / higher warming use the climate of SSP1 / SSP2 / SSP5, all with SSP2
population and income (`ECON = 2` in `country_series.py`). Do not change them per country.

### Drought tab (occurrence only)

After `export_json.py` has written `results/2026-12-08-artifact/data/<iso>.json`, add the drought forecast to it:

```bash
pixi run python experiments/multi/drought_export.py ISO
```

This is one forecast of the chance that EM-DAT records a drought starting in a year: the global occurrence model
with the year's lowest SPI-3 and SPI-12, last year's lowest SPI-12 and the country's yearly air temperature, moved to
each future year by CMIP6 changes under the three cases. It adds a `drought` key (past fit, future by case, flags) to
the same JSON. It needs `data/idata/drought/temperature/drought_rain_t2m.nc` (fit by
`experiments/drought/temperature.py`) and `data/processed/fiscal/tas_yearly.parquet` (built once by
`experiments/multi/tas_country_years.py`, about 5 minutes); if either is missing, run it first and say so. It takes a
few minutes, so run it in the background. The country must be in the 190-country drought panel; if it is not, skip
the drought key and tell the user (the page then simply shows no Drought tab for that country).

Read the printed line: recorded drought-start years against the model's expected total with its 89% range, and the
2055 ratio per case. Show these `drought.flags` to the user too. The tab shows one forecast only: never add rain-only
or other model variants to the page, and do not put drought into the flood and storm totals. It is occurrence only
(no damage or deaths).

Check the log for: a non-zero exit; the printed "outside 75%" counts (about a quarter of years is expected);
anything that says a series was skipped. Open the written JSON and confirm `series` holds damage and deaths with
non-empty `past`, `future` and `curves`.

## 2. Look at the result before publishing

Read the `flags` list in the JSON. These are the reliability notes the page shows. Summarise them for the user in
a sentence or two (for example: the model gives far more than was recorded, or the record is in the model's tail).
If the 2014-23 recorded total sits outside the model's 90% range for damage or deaths, say that plainly.

The page shows damage and deaths, and a Drought tab where the `drought` key exists. People affected is still computed and exported but the page does not use it
(removed on 8 Dec 2026 because of the caveats). Do not add the tab back.

## 3. Add to the artifact

1. Add the country to `results/2026-12-08-artifact/data/countries.json` as `"ISO": "English short name"`.
   Keep it sorted by name.
2. Find the artifact by its title, "Country Disaster Outlook", in the user's artifact list. The user and other sessions edit it too, so
   before publishing, `Artifact read` it (with `path` `index.html`) and build on the live version. Never republish an
   old local copy of `index.html`.
3. Publish with `files` mapping `data/<iso>.json` and `data/countries.json` to their local paths. Add no other
   files unless the page code changed. The page's code (including the Drought tab) loads country files on demand, so
   no page change is needed.
4. Give the user the artifact link with `#<iso>` appended (the page reads the hash), for example `<artifact link>#npl`.
   Say the artifact is private until the user shares it.

## 4. Do not

- Commit or push anything under `results/` (it contains EM-DAT-derived values; licence: no redistribution).
- Post to GitHub, or push, as part of this skill.
- Fill gaps silently. If the country cannot be run, say which input is missing and stop.
- Compare countries' levels in the summary without noting each country's fit flags.

## Reference

- Warming definition used on the page: global mean temperature above 1850-1900 (HadCRUT5 observed; models
  re-based to 1995-2014 plus 0.87 °C), 20-year windows from 9 years before to 10 after. Shown against observed
  yearly values 1980-2025 from `data/observed.json`.
- Pipeline code: `experiments/multi/{country_series,pack,export_json}.py`, `experiments/people/`,
  `experiments/drivers/decompose.py`, `experiments/fiscal/curves.py`; drought: `experiments/multi/drought_export.py`,
  `experiments/multi/tas_country_years.py`, `experiments/drought/{temperature,project_temperature}.py`
  (summary in `results/2026-12-08-drought-temperature/summary.md`).
- Outputs per country: `results/2026-12-08-multi/<iso>-*` (csv, png, md) and
  `results/2026-12-08-artifact/data/<iso>.json`.
