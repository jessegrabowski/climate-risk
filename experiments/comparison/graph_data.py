"""
Numbers behind the comparison graphs: the old model (the published specification as the repository ported it:
``frequency_stage2.nc`` and ``damage_stage2.nc``) against the new one (``experiments/fiscal``, candidate i), computed
from the saved fits. Written to ``results/2026-12-02-model-comparison/``:

    score_gains.csv     held-out gain of the main specification's counts over the published one (the other gains are
                        read from earlier result files by ``graphs.py``)
    old_totals.csv      recorded total loss against the simulated totals of the old pipeline (count x loss), 1981-2023
    old_calibration.csv recorded losses' place in the old model's predicted size distribution
    levels.csv          expected yearly loss 2014-23 of the old and new model against the record, by country

Usage: ``pixi run python experiments/comparison/graph_data.py``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from spec import FREQUENCY, IDATA, build_panel, load_experiment

from climate_risk.models import damage, frequency
from climate_risk.models.damage import TARGET as DAMAGE_TARGET
from climate_risk.models.damage import _prepare_panel as prepare_damage
from climate_risk.models.frequency import _prepare_panel as prepare_frequency
from climate_risk.replication_data import create_replication_data

tail = load_experiment("main_spec", "size_tail", "size_tail")
unpriced = tail.unpriced
counts_test = load_experiment("hazard_frequency", "forecast", "forecast_test")
RESULTS = Path("results/2026-12-02-model-comparison")
CACHE = Path("data")
SEA = ["MMR", "THA", "LAO", "KHM", "VNM", "IDN", "MYS", "PHL", "TLS"]
AREAS = {c: [c] for c in ["IND", "LAO", "NPL", "ZMB", "BFA", "CRI", "MAR"]} | {"sea": SEA}
RECENT = (2014, 2023)
THIN = 4


def score_gains() -> None:
    """Held-out 2011-23 log score of the main specification's counts minus the published list's, by country."""
    train, test, _ = unpriced.split_of.split()
    observed = test[frequency.TARGET].to_numpy().astype(int)
    scores = {}
    for name, path, features in (
        ("published", IDATA / "forecast_d_published.nc", counts_test.SPECS["d_published"]),
        ("main", IDATA / "forecast_main.nc", FREQUENCY),
    ):
        with xr.open_datatree(path) as idata:
            idata.load()
            draws = counts_test.held_out_draws(idata, train, test, features, np.random.default_rng(1))["held"]
        scores[name] = counts_test.log_density(observed, *draws)
    difference = scores["main"] - scores["published"]
    row = {
        "gain": float(difference.sum()),
        "se_countries": float(counts_test.clustered_se(difference, test["ISO"].to_numpy())),
        "se_rows": float(np.sqrt(difference.size * difference.var(ddof=1))),
    }
    pl.DataFrame([row]).write_csv(RESULTS / "score_gains.csv")
    print("held-out counts, main minus published:", row, flush=True)


def old_posteriors():
    fq = xr.open_datatree(IDATA.parent / "frequency_stage2.nc")
    dm = xr.open_datatree(IDATA.parent / "damage_stage2.nc")
    panel = create_replication_data(CACHE)
    panel = frequency._with_ln_population(panel)
    return fq, dm, prepare_frequency(panel), prepare_damage(panel)


def old_linear(idata: xr.DataTree, rows, features: list[str]) -> np.ndarray:
    """softplus-free linear part, draws x rows: country effect + standardised covariates @ beta."""
    posterior = idata["posterior"].to_dataset().stack(s=("chain", "draw"))
    posterior = posterior.isel(s=np.arange(0, posterior.sizes["s"], THIN))
    country = posterior["country_effect"].transpose("s", "ISO")
    column = country.indexes["ISO"].get_indexer(rows["ISO"].to_numpy())
    assert (column >= 0).all()
    x = rows[[f"{f}__standardized" for f in features]].to_numpy()
    beta = posterior["beta"].sel(feature=features).transpose("s", "feature").to_numpy()
    return country.to_numpy()[:, column] + beta @ x.T


def old_totals_and_levels() -> None:
    fq, dm, frows, drows = old_posteriors()
    assert (frows["ISO"].to_numpy() == drows["ISO"].to_numpy()).all() and (frows["date"] == drows["date"]).all()
    recorded = drows[DAMAGE_TARGET].to_numpy()  # thousand US$, zero where nothing was recorded
    # Totals: the posterior predictive count times the posterior predictive loss of each row, as the old curves do.
    count = fq["posterior_predictive"][frequency.TARGET].stack(s=("chain", "draw")).transpose("s", "obs_id")
    loss = dm["posterior_predictive"][DAMAGE_TARGET].stack(s=("chain", "draw")).transpose("s", "obs_id")
    product = (count.to_numpy() * loss.to_numpy()).astype(np.float64)
    years = (
        frows["date"].dt.year.to_numpy() if hasattr(frows["date"], "dt") else np.array([d.year for d in frows["date"]])
    )
    rows = []
    for label, mine in (("1981-2023", np.ones(len(years), bool)), ("2011-2023", years >= 2011)):
        simulated = product[:, mine].sum(axis=1) / 1e6
        low, high = np.quantile(simulated, [0.055, 0.945])
        rows.append(
            {
                "model": "old",
                "period": label,
                "recorded_busd": float(recorded[mine].sum() / 1e6),
                "simulated_median": float(np.median(simulated)),
                "lb": float(low),
                "ub": float(high),
            }
        )
    pl.DataFrame(rows).write_csv(RESULTS / "old_totals.csv", float_precision=2)
    print(pl.DataFrame(rows), flush=True)

    # Calibration of the old model's loss size: where each recorded loss falls in the predicted distribution.
    mu = np.maximum(np.logaddexp(0.0, old_linear(dm, drows, damage.FEATURES)), damage.MIN_MU)
    sigma = dm["posterior"]["sigma"].stack(s=("chain", "draw")).to_numpy()[::THIN][:, None]
    priced = recorded > 0
    place = norm.cdf((np.log(recorded[priced]) - mu[:, priced]) / sigma).mean(axis=0)
    pl.DataFrame(
        [
            {"point": p, "share_below": float((place < p).mean()), "losses": int(priced.sum())}
            for p in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
        ]
    ).write_csv(RESULTS / "old_calibration.csv", float_precision=4)

    # Expected yearly loss at each row's own covariates: count mean x chance of a loss x mean size.
    mu_count = np.clip(np.logaddexp(0.0, old_linear(fq, frows, frequency.FEATURES)), frequency.MIN_MU, frequency.MAX_MU)
    psi_count = fq["posterior"]["psi"].stack(s=("chain", "draw")).to_numpy()[::THIN][:, None]
    psi_size = dm["posterior"]["psi"].stack(s=("chain", "draw")).to_numpy()[::THIN][:, None]
    old_expected = psi_count * mu_count * psi_size * np.exp(mu + sigma**2 / 2)  # thousand US$
    iso = drows["ISO"].to_numpy()
    recent = (years >= RECENT[0]) & (years <= RECENT[1])
    return old_expected, iso, recent, recorded


def new_expected(panel: pl.DataFrame) -> np.ndarray:
    """Draws x panel rows of the new model's expected yearly loss (chance version b x mean size), thousand US$."""
    with xr.open_datatree(IDATA / "size_skewed_by_size_all.nc") as idata:
        p = tail.parts(idata, panel, panel, THIN)
    with xr.open_datatree(IDATA / "all_occurrence_b.nc") as idata:
        chance = expit(unpriced.linear(idata, panel, panel)[::THIN])
    return chance * tail.expected_size(p)


def levels() -> None:
    old_expected, old_iso, old_recent, _ = old_totals_and_levels()
    panel = unpriced.flags(build_panel())
    new = new_expected(panel)
    iso, year = panel["ISO"].to_numpy(), panel["year"].to_numpy()
    recorded = panel[DAMAGE_TARGET].fill_null(0).to_numpy()
    recent = (year >= RECENT[0]) & (year <= RECENT[1])
    rows = []
    years = RECENT[1] - RECENT[0] + 1
    for area, members in AREAS.items():
        mine = np.isin(iso, members) & recent
        new_total = new[:, mine].sum(axis=1) / years / 1000
        old_mine = np.isin(old_iso, members) & old_recent
        old_total = old_expected[:, old_mine].sum(axis=1) / years / 1000
        rows.append(
            {
                "area": area,
                "recorded_musd_per_year": float(recorded[mine].sum() / years / 1000),
                "old_median": float(np.median(old_total)),
                "old_lb": float(np.quantile(old_total, 0.055)),
                "old_ub": float(np.quantile(old_total, 0.945)),
                "new_median": float(np.median(new_total)),
                "new_lb": float(np.quantile(new_total, 0.055)),
                "new_ub": float(np.quantile(new_total, 0.945)),
            }
        )
    table = pl.DataFrame(rows)
    table.write_csv(RESULTS / "levels.csv", float_precision=2)
    print(table, flush=True)


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    score_gains()
    levels()
