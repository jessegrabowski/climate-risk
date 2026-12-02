# Data loaders for climate hazard covariates

These modules fetch or read the gridded climate fields behind the local hazard covariates (issue #239) and reduce
them to one value per cell or per administrative unit and year. They sit in `climate_risk/data/`. None of them
ships data: everything is downloaded into the cache directory, which is git-ignored.

## Credentials

Everything from the Copernicus Climate Data Store (CDS) and the Early Warning Data Store (EWDS) reads the key from
`~/.cdsapirc` and from nowhere else:

```
url: https://cds.climate.copernicus.eu/api
key: <your personal access token>
```

`copernicus.make_client` takes the key from that file for either store. Error text is scrubbed of the key before it
is raised or logged. Each dataset's licence has to be accepted once on its page in the store before the first
request; a refusal stops the run and shows the store's text.

CHIRPS, ADT-HURSAT and the other NOAA, UCSB and IRI sources need no login. The SSP file is public but its licence
restricts redistribution, so it is placed in the cache by hand (see below).

## What is here

| Module | Fetches or computes | Source and licence | Needs |
|---|---|---|---|
| `copernicus` | Request builders and a retrying, key-scrubbing download for ERA5, ERA5-Land and GloFAS | Copernicus licence, CC-BY 4.0 compatible | `~/.cdsapirc` |
| `global_stats` | One year of a global field to annual per-pixel statistics (wettest 5 days, totals, soil water, GloFAS annual maximum, days above a return level) | ERA5, ERA5-Land, GloFAS as above | none |
| `chirps` | CHIRPS v3 (daily, pentad) and v2 via the IRI Data Library, clipped to a box | Public domain, cite Funk et al. 2015 | none |
| `cmip6` | CMIP6 yearly wettest-5-day index (`sis-extreme-indices-cmip6`) | Copernicus licence | `~/.cdsapirc` |
| `cmip6_tas` | CMIP6 monthly temperature, reduced to yearly global means or fields | Copernicus licence | `~/.cdsapirc` |
| `cmip6_pr` | CMIP6 monthly precipitation, in millimetres per month | Copernicus licence | `~/.cdsapirc` |
| `drought_stats` | Standardized precipitation index and monthly anomalies from monthly fields | computed | none |
| `flood_events` | River-flood events from runs of high daily GloFAS discharge | computed | none |
| `gtsm` | Daily maximum storm surge at coastal stations | CC-BY 4.0 | `~/.cdsapirc` |
| `adt_hursat` | Satellite estimates of cyclone intensity, one file per storm | NOAA/NCEI public data | none |
| `tc_winds` | Modelled cyclone winds on a lattice from IBTrACS tracks (optional, needs CLIMADA) | IBTrACS, see `ibtracs` | separate CLIMADA environment |
| `ssp` | SSP population and GDP-per-capita paths (release 3.2) | IIASA SSP database; redistribution restricted | file placed by hand |
| `global_temperature` | HadCRUT5 annual global mean temperature | Open Government Licence v3 | none |
| `global_population` | GHS-POP summed onto a coarser covariate lattice | European Commission reuse notice | GHS-POP cache (`ghsl`) |
| `covariate_table`, `point_extract`, `resample` | Reduce grids to model cells, administrative units or points, weighted by population | computed | none |
| `reporting` | World Bank internet use and mobile subscriptions per country and year | World Bank WDI, CC-BY 4.0 | none |

## CLIMADA

`tc_winds` imports CLIMADA inside the function that needs it, so importing the module costs nothing. CLIMADA
cannot be installed into the pixi environment because its dependency stack conflicts with it. Create a separate
environment, for example `micromamba create -n climada_env -c conda-forge climada`, call
`tc_winds.annual_maximum_wind` there for each year, and save the result (one array per year). Read those files in the
main environment and use `tc_winds.threshold_fields` and `resample.atom_year_table` to get country or unit values.
The tests use a stand-in for CLIMADA and run in the main environment.

## SSP data

Download `ssp_basic_drivers_release_3.2_full.xlsx` from the IIASA SSP database (`ssp.SSP_FILE_URL`) into the cache
directory. `ssp.load_ssp_paths(cache_dir, names)` reads it. Do not commit the file or tables cut from it. The
licence text in `ssp.SSP_BASIC_ELEMENTS` should be checked against the database's terms before the file is shared.

## Not included

- The scripts that run the downloads year by year, claim years between workers and save results; they stay with the
  experiments that use them.
- Anything that fits or projects a model.
- Place configs, EM-DAT and GADM files, the SSP workbook, and every derived table.
- The cyclone storm-cell and exposure steps, which depend on place configs and GADM units.
