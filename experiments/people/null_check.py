"""
Null-hazard check of the people size models: simulate ln(value) from the fitted model with the four hazard slopes set to 0 (all else at
posterior means), refit, and compare the hazard slopes with 0. Pass: mean estimate within half the mean posterior SD.
Usage: ``pixi run python experiments/people/null_check.py deaths|affected <k> ...`` then ``... deaths|affected summary``.
"""

import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import people_model as m

from spec import DAMAGE, HAZARDS

from climate_risk.models.damage import MIN_MU
from climate_risk.sample import sample_or_load
from climate_risk.stats.scaling import standardize

OUT = Path("results/2026-12-07-people")
NULL_FITS = Path("data/idata/people/null")


def simulate(series: str, k: int) -> pl.DataFrame:
    panel = m.load_panel()
    cfg = m.CONFIG[series]
    post = az.from_netcdf(m.FITS / f"{series}_size.nc").posterior
    ce = post["country_effect"].mean(("chain", "draw")).to_series()
    walk = post["year_effect"].mean(("chain", "draw")).to_series()
    beta = post["beta"].mean(("chain", "draw")).to_series().copy()
    beta[[h for h in HAZARDS]] = 0.0
    sigma, slope = float(post["sigma"].mean()), float(post["spread_slope"].mean())
    _, scaled = standardize(panel.to_pandas(), DAMAGE)
    yes = scaled[f"{series}_yes"].to_numpy().astype(bool)
    X = scaled[[f"{f}__standardized" for f in DAMAGE]].to_numpy()
    latent = ce.loc[scaled["ISO"]].to_numpy() + X @ beta.loc[DAMAGE].to_numpy() + walk.loc[scaled["year"]].to_numpy()
    mu = np.clip(np.log1p(np.exp(latent)), MIN_MU, np.inf)
    spread = sigma * np.exp(slope * (np.clip(mu, *cfg["span"]) - cfg["centre"]))
    rng = np.random.default_rng(100 + k)
    z = rng.standard_normal(len(mu))
    if cfg["skewed"]:
        a = float(post["skew"].mean())
        d = a / np.sqrt(1 + a**2)
        z = d * np.abs(rng.standard_normal(len(mu))) + np.sqrt(1 - d**2) * z
    sim = np.exp(mu + spread * z)
    target = m.TARGET[series]
    return panel.with_columns(pl.Series(target, np.where(yes, sim, panel[target].to_numpy())))


def run(series: str, k: int) -> None:
    NULL_FITS.mkdir(parents=True, exist_ok=True)
    panel = simulate(series, k)
    model = m.size_model(panel, series)
    idata = sample_or_load(
        str(NULL_FITS / f"{series}_null_{k}.nc"), model=model, sample_kwargs=m.size_kwargs(model, series)
    )
    post = idata.posterior
    div = int(idata.sample_stats["diverging"].sum()) if "diverging" in idata.sample_stats else -1
    rows = [
        {
            "set": k,
            "parameter": h,
            "estimate": float(post["beta"].sel(feature=h).mean()),
            "sd": float(post["beta"].sel(feature=h).std()),
        }
        for h in HAZARDS
    ]
    pl.DataFrame(rows).with_columns(pl.lit(div).alias("divergences")).write_csv(OUT / f"null_{series}_{k}.csv")
    print("done", series, k, flush=True)


def summary(series: str) -> None:
    rows = pl.concat([pl.read_csv(f) for f in sorted(OUT.glob(f"null_{series}_[0-9].csv"))])
    out = []
    for h in HAZARDS:
        r = rows.filter(pl.col("parameter") == h)
        bias, half = float(r["estimate"].mean()), float(r["sd"].mean()) / 2
        out.append(
            {
                "series": series,
                "hazard": h,
                "datasets": r.height,
                "mean_estimate": bias,
                "half_mean_sd": half,
                "pass": abs(bias) <= half,
            }
        )
    t = pl.DataFrame(out)
    t.write_csv(OUT / f"null_check_{series}.csv", float_precision=3)
    print(t)


if __name__ == "__main__":
    s = sys.argv[1]
    if sys.argv[2] == "summary":
        summary(s)
    else:
        for k in sys.argv[2:]:
            run(s, int(k))
