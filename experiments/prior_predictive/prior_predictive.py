"""
Task 2 Dec b, step 1: prior predictive checks of the count model and the damage model (chance of a priced loss x size),
on the real rows, covariates, countries and years. No refit.

Rule fixed in the task: a prior is acceptable if the recorded value of each statistic lies inside the central 99% of its
prior predictive, and fewer than 5% of draws give a country-year loss above that year's GDP or a count above ten times the
largest recorded count. A proposal (tighter priors) is evaluated the same way but not applied to any model.

Usage: ``pixi run python experiments/prior_predictive/prior_predictive.py [--proposal]``
"""

from pathlib import Path

import design as d
import draw_priors as pr
import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit

RESULTS = Path("results/2026-12-02b-prior-recovery")
DRAWS = 1000
CHUNK = 100
SEED = 20261202
# Proposal for the damage models, tried after the check below failed for the location of ln(loss) (see the summary).
PROPOSAL = {"loc_mu": 12.0, "loc_sd": 3.0}


def counts_stats(prior_kw: dict) -> tuple[pl.DataFrame, dict]:
    design, observed = d.counts_design()
    rng = np.random.default_rng(SEED)
    rows = []
    biggest = int(observed.max())
    slope_names = [f for f in design.features if f in d.HAZARDS]
    slope_at = [design.features.index(f) for f in slope_names]
    for first in range(0, DRAWS, CHUNK):
        n = min(CHUNK, DRAWS - first)
        p = pr.counts_prior(rng, n, design, **prior_kw)
        for k in range(n):
            eta = (
                p["country_effect"][k][design.iso_idx] + p["year_effect"][k][design.year_idx] + design.X @ p["beta"][k]
            )
            mu = d.count_mean(eta)
            nb = rng.negative_binomial(p["alpha"][k], p["alpha"][k] / (p["alpha"][k] + mu))
            y = np.where(rng.random(mu.shape) < p["psi"][k], nb, 0)
            row = {
                "share_zero": float((y == 0).mean()),
                "median_count": float(np.median(y)),
                "p99_count": float(np.quantile(y, 0.99)),
                "any_above_10x_record": float((y > 10 * biggest).any()),
            }
            for name, j in zip(slope_names, slope_at, strict=True):
                shifted = d.count_mean(eta + p["beta"][k][j])
                row[f"slope_{name}"] = float((p["psi"][k] * (shifted - mu)).mean())
            rows.append(row)
    return pl.DataFrame(rows), {"observed": observed, "design": design, "biggest": biggest}


def fitted_slopes(design) -> dict[str, tuple[float, float, float]]:
    """The same per-SD change in the expected count, from the fit of the main specification (frozen 1 Dec)."""
    with xr.open_datatree("data/idata/fiscal/frequency_linear_all.nc") as idata:
        post = idata["posterior"].to_dataset().stack(s=("chain", "draw"))
        post = post.isel(s=np.arange(0, post.sizes["s"], 40))
        country = post["country_effect"].transpose("s", "ISO").to_numpy()
        year = post["year_effect"].transpose("s", "year").to_numpy()
        beta = post["beta"].sel(feature=design.features).transpose("s", "feature").to_numpy()
        psi = post["psi"].to_numpy()
        out = {}
        for f in d.HAZARDS:
            j = design.features.index(f)
            values = []
            for s in range(len(psi)):
                eta = country[s][design.iso_idx] + year[s][design.year_idx] + design.X @ beta[s]
                values.append(float((psi[s] * (d.count_mean(eta + beta[s][j]) - d.count_mean(eta))).mean()))
            out[f"slope_{f}"] = tuple(np.quantile(values, [0.055, 0.5, 0.945]))
    return out


def posterior_draws(design, count: int) -> tuple[dict, dict]:
    """Parameter draws of the fitted size and chance models, in the layout ``draw_priors`` uses."""
    out = []
    for path, extra in (
        ("data/idata/main_spec/size_skewed_by_size_all.nc", ("sigma", "spread_slope", "skew")),
        ("data/idata/main_spec/all_occurrence_b.nc", ()),
    ):
        with xr.open_datatree(path) as idata:
            post = idata["posterior"].to_dataset().stack(s=("chain", "draw"))
            post = post.isel(s=np.linspace(0, post.sizes["s"] - 1, count).astype(int))
            got = {
                "country_effect": post["country_effect"].transpose("s", "ISO").sel(ISO=list(design.isos)).to_numpy(),
                "year_effect": post["year_effect"].transpose("s", "year").sel(year=design.years).to_numpy(),
                "beta": post["beta"].sel(feature=design.features).transpose("s", "feature").to_numpy(),
            }
            got |= {name: post[name].to_numpy() for name in extra}
        out.append(got)
    return out[0], out[1]


def damage_stats(prior_kw: dict, source: str = "prior") -> tuple[pl.DataFrame, dict]:
    design, recorded, priced = d.damage_design()
    gdp = d.gdp_thousand_usd_2025(design.rows)
    year = design.rows["year"].to_numpy()
    year_ids = np.unique(year)
    rng = np.random.default_rng(SEED + 1)
    rows = []
    if source == "posterior":
        all_size, all_chance = posterior_draws(design, DRAWS)
    for first in range(0, DRAWS, CHUNK):
        n = min(CHUNK, DRAWS - first)
        if source == "posterior":
            size = {k: v[first : first + n] for k, v in all_size.items()}
            chance = {k: v[first : first + n] for k, v in all_chance.items()}
        else:
            size = pr.size_prior(rng, n, design, **prior_kw)
            chance = pr.chance_prior(rng, n, design)
        for k in range(n):
            eta_chance = (
                chance["country_effect"][k][design.iso_idx]
                + chance["year_effect"][k][design.year_idx]
                + design.X @ chance["beta"][k]
            )
            happened = rng.random(len(eta_chance)) < expit(eta_chance)
            eta_size = (
                size["country_effect"][k][design.iso_idx]
                + size["year_effect"][k][design.year_idx]
                + design.X @ size["beta"][k]
            )
            mu = np.maximum(d.softplus(eta_size), 1e-8)
            spread = size["sigma"][k] * np.exp(size["spread_slope"][k] * (np.clip(mu, *d.tail.SPAN) - d.tail.CENTRE))
            delta = size["skew"][k] / np.sqrt(1 + size["skew"][k] ** 2)
            z = delta * np.abs(rng.standard_normal(mu.shape)) + np.sqrt(1 - delta**2) * rng.standard_normal(mu.shape)
            loss = np.where(happened, np.exp(np.minimum(mu + spread * z, 700.0)), 0.0)
            yearly = np.array([loss[year == y].sum() for y in year_ids]) / 1e6  # billion US$
            gone = loss[happened]
            rows.append(
                {
                    "share_priced": float(happened.mean()),
                    "median_loss": float(np.median(gone)) if gone.size else np.nan,
                    "p99_loss": float(np.quantile(gone, 0.99)) if gone.size else np.nan,
                    "any_loss_above_gdp": float((loss > gdp).any()),
                    "share_loss_above_gdp": float((loss > gdp).mean()),
                    "mean_yearly_total_busd": float(yearly.mean()),
                    "min_yearly_total_busd": float(yearly.min()),
                    "max_yearly_total_busd": float(yearly.max()),
                }
            )
    return pl.DataFrame(rows), {"recorded": recorded, "priced": priced, "gdp": gdp, "year": year, "year_ids": year_ids}


def summarise(table: pl.DataFrame, recorded: dict[str, float], fitted: dict | None = None) -> pl.DataFrame:
    out = []
    for column in table.columns:
        values = table[column].drop_nulls().to_numpy()
        low, q25, median, q975, high = np.quantile(values, [0.005, 0.025, 0.5, 0.975, 0.995])
        row = {
            "statistic": column,
            "prior_median": median,
            "prior_025": q25,
            "prior_975": q975,
            "prior_005": low,
            "prior_995": high,
            "draws_mean": float(values.mean()),
        }
        if column in recorded:
            row["recorded"] = recorded[column]
            row["inside_central_99"] = bool(low <= recorded[column] <= high)
        elif fitted and column in fitted:
            row["recorded"] = fitted[column][1]
            row["inside_central_99"] = bool(low <= fitted[column][1] <= high)
        out.append(row)
    return pl.DataFrame(out)


# Tighter priors tried for the size model (not applied anywhere): name -> keyword arguments of ``draw_priors``.
PROPOSALS = {
    "location": {"loc_mu": 12.0, "loc_sd": 3.0},
    "location_tight": {"loc_mu": 12.0, "loc_sd": 1.5, "scale_rate": 2.0, "beta_sd": 0.5},
    "location_tight_spread": {
        "loc_mu": 12.0,
        "loc_sd": 1.5,
        "scale_rate": 2.0,
        "beta_sd": 0.5,
        "sigma_scale": 0.5,
        "slope_sd": 0.05,
    },
}


def recorded_damage(info: dict) -> dict:
    recorded_loss, priced, gdp, year, year_ids = (info[k] for k in ("recorded", "priced", "gdp", "year", "year_ids"))
    yearly = np.array([recorded_loss[year == y].sum() for y in year_ids]) / 1e6
    return {
        "share_priced": float(priced.mean()),
        "median_loss": float(np.median(recorded_loss[priced])),
        "p99_loss": float(np.quantile(recorded_loss[priced], 0.99)),
        "share_loss_above_gdp": float((recorded_loss > gdp).mean()),
        "mean_yearly_total_busd": float(yearly.mean()),
        "min_yearly_total_busd": float(yearly.min()),
        "max_yearly_total_busd": float(yearly.max()),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_tbl_width_chars(200)

    table, info = counts_stats({})
    observed = info["observed"]
    recorded = {
        "share_zero": float((observed == 0).mean()),
        "median_count": float(np.median(observed)),
        "p99_count": float(np.quantile(observed, 0.99)),
        "any_above_10x_record": 0.0,
    }
    counts = summarise(table, recorded, fitted_slopes(info["design"]))
    counts.write_csv(RESULTS / "prior_predictive_counts.csv", float_precision=5)
    print("COUNTS", counts, sep="\n")
    print("draws with a count above 10x the record:", float(table["any_above_10x_record"].mean()))

    runs = {"prior": ("prior", {}), "posterior": ("posterior", {})} | {
        f"proposal_{name}": ("prior", kw) for name, kw in PROPOSALS.items()
    }
    summary = []
    for label, (source, kw) in runs.items():
        table, info = damage_stats(kw, source)
        damage = summarise(table, recorded_damage(info))
        damage.write_csv(RESULTS / f"prior_predictive_damage_{label}.csv", float_precision=5)
        print(
            "DAMAGE",
            label,
            damage.select("statistic", "prior_median", "prior_005", "prior_995", "recorded", "inside_central_99"),
            sep="\n",
        )
        summary.append(
            {
                "setting": label,
                "draws_with_loss_above_gdp": float(table["any_loss_above_gdp"].mean()),
                "statistics_outside_central_99": ", ".join(
                    damage.filter(~pl.col("inside_central_99"))["statistic"].to_list()
                )
                or "none",
            }
        )
        print(summary[-1], flush=True)
    pl.DataFrame(summary).write_csv(RESULTS / "prior_predictive_damage_summary.csv")


if __name__ == "__main__":
    main()
