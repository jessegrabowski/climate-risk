---
name: add-data-source
description: The expectations for adding or porting a data source to climate-risk. Covers the source declaration, the loader, its transform, caching, tests, docs and gallery page, and how the work is committed and opened as a PR. Use whenever the work adds or changes a loader under climate_risk/data, ports one from another branch, adds a dataset or variable from a publisher such as the Copernicus Climate Data Store, CMIP6, ERA5, GloFAS or NOAA, writes a loader's tests or gallery page, or reviews a PR that does any of these. Use it even when the request names only the dataset ("get ERA5 precipitation in", "port Jan's GloFAS loader").
---

# Adding a data source

A source in this package is four things that always come together. A declaration says where the data
comes from and on what terms. A loader fetches it once and reads it from the cache after that. A pure
transform turns the published file into what the loader returns. A gallery page shows a reader what
they get. This skill is the checklist for all four, and each rule carries an id so a review can cite
it.

The skill is for work in a checkout of the repository. The conventions behind the rules live in the
tracked docs. Read these before writing code, and read the newest merged loader beside them, because
it shows every rule applied at once:

- [concepts/data-layer.md](concepts/data-layer.md): sources, `fetch`, `cached`, keys, fingerprints and
  the loader shape (`docs/source/user_guide/data-layer.md` in the repository)
- `docs/source/dev/style_guide.rst`: code, comments, docstrings and tests
- `docs/source/dev/docs.rst`: API pages and gallery notebooks
- `docs/source/get_started/cache-directory.rst`: what lives where under `cache_dir`
- `docs/source/get_started/data.rst`: the user-facing list of every source

Four loaders show the common cases. `climate_risk/data/co2.py` reads one file into one frame.
`climate_risk/data/adt_hursat.py` combines many files into one cached frame.
`climate_risk/data/gtsm.py` makes one Climate Data Store request per year. `climate_risk/data/chirps.py`
reads a large gridded file in place.

## 1. The declaration

### S1. Pick the kind by what the publisher allows

Use `DataSource` for a file at a URL the library may fetch, and `ApiSource` for a service that answers
a request, such as the Copernicus Climate Data Store. A file whose terms forbid automated download is a
`ManualSource`, with a `homepage` and a `sha256` that pins the release. `VendoredSource` is only for a
file no host serves any more. `data-layer.md` describes each kind. The kind decides whether code may
download the file, so the wrong kind either breaks the publisher's terms or leaves a user waiting on a
download that cannot succeed.

### S2. Check every field against the publisher's own page

`license` is the publisher's wording or name for the terms. `citation` is the citation the publisher
asks for, with its DOI where one exists. `retrieved` is the date the declaration was last checked
against the publisher's page.

### S3. Declare one source per published file

A source published as one file per year or per storm is a function that returns a `DataSource`, such
as `pentad_source(year)` or `storm_source(sid)`. A bare `filename` is the publisher's own file name,
so a reader can match a file in the cache to the file on the publisher's server.

### S4. Put constants at the top of the module that uses them

These are the host root, the dataset name, `FIRST_YEAR` and `LAST_YEAR`, and `FOLDER` for a source
that keeps more than one file. The package has no constants module, because a shared one makes every
source import every other source's settings.

## 2. The loader

### L1. Use the fixed signature

```python
def load_x(<what selects the data>, cache_dir: Path, *, force_reload: bool = False) -> <frame or array>:
```

`cache_dir` is the only path argument and has no default. `force_reload` downloads the source again
and rebuilds anything derived from it. Arguments after `cache_dir` are keyword-only. The package has no
default data location, so a default `cache_dir` would write gigabytes somewhere the user never chose.

### L2. Fetch raw files only through `fetch` or `copernicus.retrieve`

A single file goes at the top of `cache_dir` under the publisher's name. A source with many files goes
under `cache_dir / FOLDER`, and the folder is added to `cache-directory.rst`. A Climate Data Store
answer goes through `retrieve(dataset, request, target, force=force_reload)`. It writes a `.part` file
first, and it raises with the setup steps when no key is configured. `fetch` also writes to a `.part`
file and moves it into place when complete. A loader that downloads by its own means can leave a
truncated file that every later call reads as a cache hit.

### L3. Cache the unit the publisher serves, once

Request and keep what the publisher hands out as one piece, such as a year's global file, a model's
whole run or the full catalog. The caller selects a region, a country or a range of years from what
the loader returns. A request keyed by a free bounding box or by an arbitrary set of years is not
allowed, because every new box or set is a new download of data already on disk. When a global request
is impossible, because the service refuses it or it would not fit on disk, say so in the PR. Then key
the request by a fixed, declared unit such as one place config.

### L4. Return large gridded data lazily

When a year of the globe will not fit comfortably in memory, return the array backed by the open file,
as `load_chirps_pentads` does with `xr.open_dataset(path, engine="h5netcdf")` and no `.load()`. The
docstring states how large the whole array is. Small data is read and loaded inside a `with` block.

### L5. Cache derived frames with a fingerprint

Anything the loader computes from downloaded files, such as many files combined into one frame, is
written through `cached(cache_dir, name, build, fmt, params={"reading": builder_fingerprint(...)},
force=force_reload)`. The fingerprint covers `build`, the transform functions and the source
declarations it reads, so a changed transform writes a new entry. Key parameters are `str` or `int`
and contain no `.`.

### L6. Refuse what cannot be served before any network call

A year outside `FIRST_YEAR` to `LAST_YEAR`, or an experiment outside the declared set, raises
`ValueError` with the valid range in the message. A record that is still growing has no `LAST_YEAR`,
because a fixed one refuses the newest year and goes stale every January. The check runs before
`fetch` or `retrieve` is
called, because a Climate Data Store request can sit in the queue for minutes before the service
refuses it.

### L7. Document the contract in the docstring

The docstring is numpydoc, with `Parameters`, a named `Returns` entry such as `precip : DataArray`, and
an `Examples` section holding a lead-in sentence and then a `.. code-block:: python` call
(`style_guide.rst` requires the lead-in every time). It states the cache folder, the size of a
cold download when that is large, and any key or license the user must set up. It has no `Raises`
section. The API reference page is built from this docstring, so it is the only documentation most
users read.

## 3. The transform

### T1. Write a pure function from the published file to the returned object

`transform_x(raw) -> frame` reads nothing from disk and writes nothing. The tests exercise it without a
network.

### T2. Keep the publisher's names

Variables, columns and dimensions keep the names the file gives them, such as `tp`, `t2m`, `swvl1`,
`avg_dis`, `tas`, `pr`, `rx5dayETCCDI`, `WindSpeed`, `lat` and `lon`. A reader must be able to match
every name to the publisher's documentation, so the transform renames nothing.

### T3. Keep the publisher's units

The transform converts no units. Kelvin stays kelvin, meters of water stay meters, and evaporation the
file counts as negative stays negative. A conversion made for readability is still a conversion. A
converted value can no longer be checked against the publisher's documentation, and two loaders that
convert the same quantity differently disagree without any error. The docstring and the gallery page
state each unit, and code that uses a value converts it there.

### T4. Limit the transform to decoding

The transform may turn the fill value into NaN or null, parse timestamps, round coordinates the file
stores with float noise (`chirps.transform_chirps_pentads`), wrap longitude into -180 to 180 and sort
an axis. It may also fix a documented defect in the published file, such as a clock past midnight in
ADT-HURSAT. The docstring or a one-line comment states each of these as a fact about the file.

### T5. Decode with the library that already does it

xarray decodes CF time. It decodes model calendars such as noleap and 360_day through cftime, with
`decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)`. cftime is not yet a dependency, so the first
loader that needs it adds it under C7. polars parses dates. Do not hand-write a calendar, a date parser
or a unit system. Hand-written calendar code gets leap years, 360-day years and reference dates wrong
in ways a small test file does not show.

### T6. Read the layout the publisher ships

The transform reads the variable names and dimensions of the real file and has no fallback for
alternatives the file might use, such as `"valid_time" or "time"` or `avg_dis` or `dis24`. When a real
file has a quirk, handle that quirk and test it with the real identifier that showed it. A fallback
is a branch no real file exercises, and it turns a change in the publisher's layout, which should fail
loudly, into a silent read of the wrong variable.

### T7. Keep indices and statistics out of the loader module

An index or statistic computed from loaded data belongs in the code that uses it. That covers Rx5day,
an annual peak, a yearly mean and a standardized index. Each of these fixes a window, a threshold or a
baseline, and those are choices of the analysis. A loader returns what the publisher published. An
index the publisher serves, such as the Climate Data Store's Rx5day, is a source like any other.

## 4. Code

### C1. Pass arguments by keyword

Omit the keyword only where it adds nothing, as in `np.add(a, b)`. A shared helper never takes a
callable plus a positional list of settings.

### C2. Widen an existing function before writing a sibling

Two loaders that differ only in a variable name are one loader with a `variable` argument.

### C3. Make a value the service may refuse a required argument

An ensemble member or a file version that the service refuses for some inputs has no default. A
default that works for one model fails for another with a service error far from the call that chose
it.

### C4. Write only checks that can fire

Validate only where a wrong value would otherwise surface as a confusing error downstream. Error
messages name the fix.

### C5. Describe the code as it is

Comments and docstrings state what the code does now. They carry no history and no justification
written for a reviewer. Modules have no docstring, section-divider comments are not used, and the text
is ASCII.

### C6. Keep `climate_risk.data` free of pymc, arviz, sklearn and matplotlib

Loading data must work in an environment without the modeling stack. Nothing enforces this, so check
the imports by hand.

### C7. Change dependencies only when the loader needs a new one

Pin the new dependency the same way in `pyproject.toml` and the lockfile.

## 5. Tests

`tests/data/test_<module>.py` mirrors the module. Match the newest test files in that folder.

### X1. Build the input as published

A helper writes a small file in the publisher's real layout, with its names, dtypes, fill value, time
encoding and quirks. Its docstring says what it imitates.

### X2. Fake the network at the edge

A `DataSource` test publishes bytes with the `serve_downloads` fixture from `tests/conftest.py`. A
Climate Data Store test sets `CDSAPI_KEY` and replaces `copernicus.cdsapi.Client` with a fake whose
`retrieve` writes the answer and records the request. Assertions check what was requested, and never
how the client was constructed. The request is the loader's contract with the service. The client's
construction belongs to `copernicus.retrieve` and cdsapi, and a test pinned to it breaks on any
change there.

### X3. Write the tests every loader has

- the transform keeps the published values, names and units, and decodes what it should
- a cold call downloads into the right place, and a second call downloads nothing
- a request outside the record is refused before any network call, at both ends of the range
- each defect of the real file that the transform handles, with the real identifier in the docstring

### X4. Add a `DataSource` to `SOURCES` in `tests/data/test_source.py`

A family of files sharing a URL pattern gets one representative. Run
`pytest tests/data/test_source.py --run-network -k <NAME>` to check it. Publishers move files without
notice, and this check finds a dead URL before a user's run does.

### X5. Assert values

An assertion on `is not None`, a length or a dtype alone misses wrong values. A test that reimplements
the transform in its assertion checks nothing.

## 6. Docs

### D1. List the new names in `docs/source/api/data.rst`

The loader goes under "Loaders" and each transform under "Pure transforms". Each source function or
request builder goes in the list beside `~gtsm.gtsm_surge_request`.

### D2. Add a row to `docs/source/get_started/data.rst`

The row goes in the table for the source's kind: "Sources you must obtain by hand", "Sources that
download themselves", "Services queried live" or "Services that need a key". It gives what the source
is, the license and the loader. A source that is large to download gets a sentence with its measured
size and cold-build time.

### D3. Add the folder to `docs/source/get_started/cache-directory.rst`

The new `FOLDER` goes in the list of subdirectories, in alphabetical order.

## 7. The gallery page

The page is `examples/<section>/<name>.ipynb`, where the section is `climate`, `economic`,
`geospatial` or `hazard`. Copy the structure of `examples/hazard/gtsm.ipynb`:

1. `# Title`, then `## What this is`: one paragraph on what the data is, who publishes it and what it
   covers.
2. `## Provenance`: one sentence naming the declaration, then a code cell rendering every field of the
   declaration as a markdown table, with a `publisher` row added. It is the only markdown output on
   the page.
3. `## Loading it`: what the call downloads, where it goes, and what it needs, such as a key, a license
   or time.
4. The imports cell, with `configure_plot_style(add_grid=True)` and the `climate_risk` logger set to
   WARNING, then the load cell with `cache_dir = Path("data")`.
5. `## What you get` with the returned object displayed, then `## Units` as a table of every field.
6. `## Coverage`: a short printed or tabled summary computed from the data.
7. One or two figures, each under a markdown cell saying what the reader sees. The last figure is
   5.5x4.5, because the gallery card is its center square.
8. `## Gotchas`: each thing that will trip a user, as an italic lead sentence and a short paragraph.

### G1. Take every number in the prose from the data

Run the loader on real data, then write the text from what the cells print. A claim no cell shows is
checked before it goes in.

### G2. Commit the page executed in order from a fresh kernel, with no error outputs

The docs build does not execute notebooks (`nb_execution_mode = "off"`), so the saved outputs are what
the gallery shows.

### G3. Register the page in `DECLARED` in `tests/test_gallery_pages.py`

The entry maps `"<section>/<name>"` to the declaration the provenance table renders.

### G4. Show only the shape of data whose terms forbid redistribution

The page still needs one figure the terms allow. A page with no figure gets a placeholder card.

### G5. Compute every derived quantity correctly for the published calendar and units

This covers every number the docstring, an example or the page computes from the loaded data: a
monthly total, a yearly mean, an annual peak, a rolling window, an area mean. Check each against the
file's own calendar and units before writing it. A mean daily rate for each month is weighted by that
month's days when averaged into a year, and the days come from the model's calendar, so the calendar
has to survive the transform. An area mean over a latitude-longitude grid is weighted by the cosine
of latitude. A total over a window of days needs every day present. These numbers are what a reader
copies into their own analysis, and a wrong one raises no error anywhere.

## 8. Commits and the PR

### P1. Open one PR per source, branched from `main`

When a PR needs another unmerged PR, stack it on that branch, set the base to that branch, and say so
in the body.

### P2. Make two commits

`Add the <source> loader` holds the module, its tests, the docs and the `test_source.py` entry. `Add a
<source> page to the gallery` holds the notebook and its `DECLARED` entry. The suite passes at each. The
loader can then be reviewed, and reverted, apart from the page.

### P3. Fold fix-ups into the commit they fix

A formatting or typing fix to an unmerged commit is folded into that commit before the PR is opened or
updated.

### P4. Rebase onto the base branch

A branch is brought up to date with `git rebase`. A merge commit in a PR is rewritten away. A merge
commit holds conflict resolutions no reviewer sees as a diff, and it breaks the rule that every commit
on `main` passes the suite on its own.

### P5. Write each commit message as one imperative line of at most 79 characters

Add a body only when the reason is invisible in the diff. Commits carry no attribution trailer.

### P6. State in the PR body what was added and where it departs from the code being ported

The body is prose, without headings, file lists or a test inventory.

## Reviewing against this skill

Read the PR's real diff with `git diff <base>..<head>`, where the base is the branch it actually sits
on. Read each file at the head ref with `git show <head>:<path>`, without checking the branch out. For
each rule, record pass, fail with `path:line`, or not applicable. G5 takes the most work, because
it means redoing the arithmetic of every derived number, and a review that checks only conventions
misses it. Run the module's tests and
`ruff check` on the changed Python files. Report failures only, each with its rule id, its site and the
edit that fixes it.
