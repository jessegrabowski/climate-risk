"""
Task 8 Dec, part (b), step 4: yield anomaly on the crop-season drought hazard, pass rules, valuation, return levels.

Rows: country x crop x harvest year 1981-2023 (``crops.py``), hazards from ``hazards.py`` (one value per country-year, shared by
the country's crops).
Anomaly: ln(yield / trend yield), trend = Theil-Sen line of ln(yield) on year, per country-crop.
    full      all years 1981-2023 (rules 1-3, valuation)
    past      expanding: the trend at year t uses only years up to t, at least 10 (so harvest years 1990-2023)
    frozen    fitted on 1981-2010 and extended unchanged to 2011-2023 (forecast test, rule 4)
Model: anomaly[c,k,t] ~ Normal(a[c,k] + b[c,k] * hazard[c,t], sigma[c,k]); b = mu + country part + crop part (partially pooled);
a and ln sigma partially pooled. Hazards are z-scores within country, negative = drier, so a drier-is-worse yield effect is b > 0.
**The task's rule 1 is written for the loss direction: pooled slope of yield anomaly on the dryness index being positive here
(drier lowers yield) with the 89% interval above 0.** Rules (fixed before the results):
    1  pooled slope mu has 89% interval excluding 0 on the drier-lowers-yield side
    2  placebo slope (next year's hazard) has 89% interval including 0
    3  PSIS-LOO gain over the no-hazard model is at least 2 standard errors (observation level, as written; the country-year
       grouped version, which does not count a country's crops as independent, is reported beside it)
    4  forecast test: model fitted on 1981-2010, log score of 2011-2023 beats the no-hazard model fitted the same way
The task passes if one hazard (SPEI-3, SPEI-6 or soil moisture) passes all four.
Valuation: per crop (trend yield - predicted yield) x harvested area x trend price, floored at 0 (also unfloored), 2025 US$, share of
real GDP (World Bank constant 2015 US$ x 100/73.6208); the same from observed anomalies; return levels (empirical; simulated with
parameter uncertainty and a normal hazard).

Usage: ``pixi run python -I experiments/drought_damage/model.py [max12]``
Output: results/2026-12-08-drought-damage/ (slopes.csv, rules.csv, loss.csv, return_levels.csv, cereals.csv)
"""

import logging
import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl
import pymc as pm

from scipy.special import logsumexp
from scipy.stats import norm, theilslopes

from climate_risk.data_functions.emdat_processing import load_emdat_events

HAZARD_DIR = Path("results/2026-12-08-drought-damage")
OUT = HAZARD_DIR / sys.argv[1] if len(sys.argv) > 1 else HAZARD_DIR  # ``max12``: the sensitivity run
HAZARDS = {
    "spei3": "z_spei3_min",
    "spei6": "z_spei6_end",
    "soil": "z_soil_min",
    "spi3": "z_spi3_min",
    "spi6": "z_spi6_end",
}
RULE_HAZARDS = ("spei3", "spei6", "soil")
USD_2025_OVER_2015 = 100.0 / 73.6208
RETURNS = (2, 5, 10, 25, 50, 100)
SAMPLE = {"chains": 4, "draws": 1000, "tune": 1000, "target_accept": 0.95, "random_seed": 1, "progressbar": False}
THIN = 400
_log = logging.getLogger("crop_model")


def trends(panel: pl.DataFrame) -> pl.DataFrame:
    """Add ln yield anomalies for the three trends."""
    parts = []
    for (_, _), g in panel.sort("year").group_by(["ISO", "crop"], maintain_order=True):
        g = g.filter(pl.col("yield_kg_ha") > 0)
        year = g["year"].to_numpy().astype(float)
        ly = np.log(g["yield_kg_ha"].to_numpy())

        def line(mask: np.ndarray, ly: np.ndarray = ly, year: np.ndarray = year) -> tuple[float, float]:
            slope, intercept, _, _ = theilslopes(ly[mask], year[mask])
            return intercept, slope

        a, b = line(np.ones(len(year), dtype=bool))
        full = a + b * year
        a, b = line(year <= 2010)
        frozen = a + b * year
        past = np.full(len(year), np.nan)
        for i, t in enumerate(year):
            m = year <= t
            if m.sum() >= 10:
                a, b = line(m)
                past[i] = a + b * t
        parts.append(
            g.with_columns(
                pl.Series("ln_trend_full", full),
                pl.Series("ln_trend_past", past),
                pl.Series("ln_trend_frozen", frozen),
                pl.Series("ln_yield", ly),
            )
        )
    out = pl.concat(parts)
    return out.with_columns(
        (pl.col("ln_yield") - pl.col("ln_trend_full")).alias("anom_full"),
        (pl.col("ln_yield") - pl.col("ln_trend_past")).alias("anom_past"),
        (pl.col("ln_yield") - pl.col("ln_trend_frozen")).alias("anom_frozen"),
    )


def index_of(df: pl.DataFrame) -> dict:
    keys = df.select(pl.concat_str("ISO", pl.lit("|"), "crop").alias("k"))["k"].to_numpy()
    ck_unique, ck_idx = np.unique(keys, return_inverse=True)
    iso = df["ISO"].to_numpy()
    c_unique, c_idx = np.unique(iso, return_inverse=True)
    parent = np.array([int(np.where(c_unique == k.split("|")[0])[0][0]) for k in ck_unique])
    return {"ck_idx": ck_idx, "ck": ck_unique, "c_idx": c_idx, "c": c_unique, "parent": parent}


def build(df: pl.DataFrame, anomaly: str, hazard: str | None) -> pm.Model:
    ix = index_of(df)
    nck, nc = len(ix["ck"]), len(ix["c"])
    y = df[anomaly].to_numpy()
    with pm.Model() as model:
        a_sd = pm.HalfNormal("a_sd", 0.05)
        a = pm.Normal("a", 0, a_sd, shape=nck)
        s_m = pm.Normal("s_m", np.log(0.1), 0.7)
        s_sd = pm.HalfNormal("s_sd", 0.5)
        s_z = pm.Normal("s_z", 0, 1, shape=nck)
        sigma = pm.Deterministic("sigma", pm.math.exp(s_m + s_sd * s_z))
        mu = a[ix["ck_idx"]]
        if hazard is not None:
            h = df[hazard].to_numpy()
            b_mu = pm.Normal("b_mu", 0, 0.1)
            b_c_sd = pm.HalfNormal("b_c_sd", 0.05)
            b_ck_sd = pm.HalfNormal("b_ck_sd", 0.05)
            z_c = pm.Normal("z_c", 0, 1, shape=nc)
            z_ck = pm.Normal("z_ck", 0, 1, shape=nck)
            b = pm.Deterministic("b", b_mu + b_c_sd * z_c[ix["parent"]] + b_ck_sd * z_ck)
            mu = mu + b[ix["ck_idx"]] * h
        pm.Normal("y", mu, sigma[ix["ck_idx"]], observed=y)
    return model


def fit(df: pl.DataFrame, anomaly: str, hazard: str | None) -> az.InferenceData:
    with build(df, anomaly, hazard) as model:
        idata = pm.sample(**SAMPLE)
        pm.compute_log_likelihood(idata, model=model, progressbar=False)
    div = int(idata.sample_stats["diverging"].sum())
    rhat = float(
        az.summary(idata, var_names=["a", "sigma"] + (["b_mu", "b_c_sd", "b_ck_sd"] if hazard else []))["r_hat"].max()
    )
    _log.info("fit %s %s: %d divergences, max r_hat %.3f", anomaly, hazard, div, rhat)
    idata.attrs["divergences"], idata.attrs["rhat"] = div, rhat
    return idata


def interval(x: np.ndarray, prob: float = 0.89) -> tuple[float, float]:
    """Shortest interval holding ``prob`` of the draws (highest-density interval)."""
    x = np.sort(np.asarray(x).ravel())
    k = int(np.ceil(prob * len(x)))
    widths = x[k - 1 :] - x[: len(x) - k + 1]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + k - 1])


def loo_gain(a: az.InferenceData, b: az.InferenceData, groups: np.ndarray | None = None) -> tuple[float, float]:
    """elpd(a) - elpd(b) and its SE; with ``groups`` the log-likelihoods are summed within groups first (grouped PSIS-LOO)."""
    ll = []
    for idata in (a, b):
        arr = idata.log_likelihood["y"].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
        if groups is not None:
            arr = np.stack([arr[:, groups == g].sum(axis=1) for g in np.unique(groups)], axis=1)
        d = az.from_dict({"posterior": {"x": np.zeros((1, arr.shape[0]))}, "log_likelihood": {"y": arr[None]}})
        ll.append(az.loo(d, pointwise=True))
    diff = np.asarray(ll[0].elpd_i) - np.asarray(ll[1].elpd_i)
    return float(diff.sum()), float(np.sqrt(len(diff) * diff.var()))


def draws(idata: az.InferenceData, name: str) -> np.ndarray:
    return idata.posterior[name].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()


def log_score(
    idata: az.InferenceData, train: pl.DataFrame, test: pl.DataFrame, anomaly: str, hazard: str | None
) -> float:
    """Summed log predictive density of ``test`` under a model fitted on ``train`` (country-crops of train only)."""
    ck_train = list(index_of(train)["ck"])
    keys = test.select(pl.concat_str("ISO", pl.lit("|"), "crop").alias("k"))["k"].to_list()
    keep = np.array([k in ck_train for k in keys])
    test = test.filter(pl.Series(keep))
    idx = np.array([ck_train.index(k) for k, kk in zip(keys, keep, strict=True) if kk])
    a, sigma = draws(idata, "a")[:, idx], draws(idata, "sigma")[:, idx]
    mu = a
    if hazard is not None:
        mu = mu + draws(idata, "b")[:, idx] * test[hazard].to_numpy()[None, :]
    ll = norm.logpdf(test[anomaly].to_numpy()[None, :], mu, sigma)
    return float((logsumexp(ll, axis=0) - np.log(ll.shape[0])).sum())


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    crops = pl.read_parquet(OUT / "crop_panel.parquet")
    hazards = pl.read_parquet(HAZARD_DIR / "hazards.parquet")
    panel = trends(crops).join(hazards, on=["ISO", "year"], how="left").filter(pl.col("year").is_between(1981, 2023))
    # The expanding trend has no value for the first years; NaN would be read by PyMC as missing data to impute, so make them nulls.
    panel = panel.with_columns(pl.col("anom_past", "ln_trend_past").fill_nan(None))
    panel = panel.drop_nulls(["anom_full", "area_ha"]).with_columns(pl.col("year").cast(pl.Int64))
    print(panel.group_by("ISO").agg(pl.len().alias("rows"), pl.col("crop").n_unique().alias("crops")))
    slopes, rules = [], []
    fits: dict[tuple[str, str | None], az.InferenceData] = {}

    for trend in ("full", "past"):
        anomaly = f"anom_{trend}"
        base = panel.drop_nulls([anomaly] + [h for h in HAZARDS.values()] + [f"{h}_next" for h in HAZARDS.values()])
        none = fit(base, anomaly, None)
        for name, col in HAZARDS.items():
            with_h = fit(base, anomaly, col)
            placebo = fit(base.with_columns(pl.col(f"{col}_next").alias(col)), anomaly, col)
            fits[(trend, name)] = with_h
            fits[(trend, "placebo_" + name)] = placebo
            labels = (base["ISO"] + "|" + base["year"].cast(pl.Utf8)).to_numpy()
            groups = np.unique(labels, return_inverse=True)[1]
            gain, se = loo_gain(with_h, none)
            ggain, gse = loo_gain(with_h, none, groups)
            lo, hi = interval(draws(with_h, "b_mu"))
            plo, phi = interval(draws(placebo, "b_mu"))
            ix = index_of(base)
            row = {
                "trend": trend,
                "hazard": name,
                "rows": base.height,
                "slope_median": float(np.median(draws(with_h, "b_mu"))),
                "slope_lo": lo,
                "slope_hi": hi,
                "placebo_median": float(np.median(draws(placebo, "b_mu"))),
                "placebo_lo": plo,
                "placebo_hi": phi,
                "loo_gain": gain,
                "loo_se": se,
                "loo_gain_grouped": ggain,
                "loo_se_grouped": gse,
                "divergences": with_h.attrs["divergences"],
                "rhat": with_h.attrs["rhat"],
            }
            rules.append(row)
            b = draws(with_h, "b")
            for k, label in enumerate(ix["ck"]):
                slopes.append(
                    {
                        "trend": trend,
                        "hazard": name,
                        "level": "country_crop",
                        "name": label,
                        "median": float(np.median(b[:, k])),
                        "lo": interval(b[:, k])[0],
                        "hi": interval(b[:, k])[1],
                    }
                )
            for k, label in enumerate(ix["c"]):
                bc = b[:, ix["parent"] == k].mean(axis=1)
                slopes.append(
                    {
                        "trend": trend,
                        "hazard": name,
                        "level": "country",
                        "name": label,
                        "median": float(np.median(bc)),
                        "lo": interval(bc)[0],
                        "hi": interval(bc)[1],
                    }
                )
            slopes.append(
                {
                    "trend": trend,
                    "hazard": name,
                    "level": "pooled",
                    "name": "all",
                    "median": row["slope_median"],
                    "lo": lo,
                    "hi": hi,
                }
            )

    # Forecast test: fit 1981-2010 on the frozen trend, score 2011-2023.
    anomaly = "anom_frozen"
    base = panel.drop_nulls([anomaly, *list(HAZARDS.values())])
    train, test = base.filter(pl.col("year") <= 2010), base.filter(pl.col("year") >= 2011)
    none = fit(train, anomaly, None)
    ls_none = log_score(none, train, test, anomaly, None)
    forecast = {}
    for name, col in HAZARDS.items():
        f = fit(train, anomaly, col)
        forecast[name] = (log_score(f, train, test, anomaly, col), ls_none)
    for row in rules:
        s, n = forecast[row["hazard"]]
        row["forecast_score"], row["forecast_score_none"] = s, n
    rules_df = pl.DataFrame(rules).with_columns(
        (pl.col("slope_lo") > 0).alias("rule1"),
        ((pl.col("placebo_lo") <= 0) & (pl.col("placebo_hi") >= 0)).alias("rule2"),
        (pl.col("loo_gain") >= 2 * pl.col("loo_se")).alias("rule3"),
        (pl.col("forecast_score") > pl.col("forecast_score_none")).alias("rule4"),
    )
    rules_df.write_csv(OUT / "rules.csv")
    pl.DataFrame(slopes).write_csv(OUT / "slopes.csv")
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_rows(40)
    print(
        rules_df.select(
            "trend",
            "hazard",
            "slope_median",
            "slope_lo",
            "slope_hi",
            "placebo_lo",
            "placebo_hi",
            "loo_gain",
            "loo_se",
            "loo_gain_grouped",
            "loo_se_grouped",
            "forecast_score",
            "forecast_score_none",
            "rule1",
            "rule2",
            "rule3",
            "rule4",
        )
    )

    # Valuation with the full-sample trend; slopes of the hazard with the best passing record (most rules, then largest slope).
    full = rules_df.filter(pl.col("trend") == "full", pl.col("hazard").is_in(RULE_HAZARDS))
    score = full.with_columns(
        (
            pl.col("rule1").cast(int)
            + pl.col("rule2").cast(int)
            + pl.col("rule3").cast(int)
            + pl.col("rule4").cast(int)
        ).alias("n")
    )
    chosen = score.sort(["n", "slope_median"], descending=True)["hazard"][0]
    _log.info("valuation hazard: %s", chosen)
    value(panel, fits[("full", chosen)], HAZARDS[chosen], chosen)
    cereal_check()


def gdp() -> pl.DataFrame:
    wb = pl.read_parquet("data/world_bank.parquet").select(pl.col("country_code").alias("ISO"), "year", "real_gdp")
    return wb.with_columns((pl.col("real_gdp") * USD_2025_OVER_2015).alias("gdp_2025"))


def value(panel: pl.DataFrame, idata: az.InferenceData, col: str, name: str) -> None:
    base = panel.drop_nulls(["anom_full", col]).join(gdp(), on=["ISO", "year"], how="left").drop_nulls("gdp_2025")
    ix = index_of(base)
    b = draws(idata, "b")
    rng = np.random.default_rng(1)
    pick = rng.choice(b.shape[0], THIN, replace=False)
    b = b[pick]
    h = base[col].to_numpy()
    tonnes = np.exp(base["ln_trend_full"].to_numpy()) / 1000.0 * base["area_ha"].to_numpy()  # trend yield (t/ha) x area
    exposure = tonnes * base["trend_price_usd_t"].to_numpy()  # 2025 US$ at trend yield
    ratio = 1 - np.exp(b[:, ix["ck_idx"]] * h[None, :])  # share of trend yield lost, per draw
    obs_ratio = 1 - np.exp(base["anom_full"].to_numpy())
    keys = (base["ISO"] + "|" + base["year"].cast(pl.Utf8)).to_numpy()
    cy, cy_idx = np.unique(keys, return_inverse=True)

    def agg(x: np.ndarray) -> np.ndarray:
        out = np.zeros((*x.shape[:-1], len(cy)))
        for g in range(len(cy)):
            out[..., g] = x[..., cy_idx == g].sum(axis=-1)
        return out

    gdp_cy = np.array([base["gdp_2025"].to_numpy()[cy_idx == g][0] for g in range(len(cy))])
    pred_floor = agg(np.maximum(ratio, 0) * exposure)
    pred_unf = agg(ratio * exposure)
    obs_floor = agg(np.maximum(obs_ratio, 0) * exposure)
    obs_unf = agg(obs_ratio * exposure)
    iso = np.array([k.split("|")[0] for k in cy])
    year = np.array([int(k.split("|")[1]) for k in cy])
    table = (
        pl.DataFrame(
            {
                "ISO": iso,
                "year": year,
                "hazard": name,
                "gdp_2025_usd": gdp_cy,
                "modelled_loss_usd": np.median(pred_floor, axis=0),
                "modelled_loss_lo": np.quantile(pred_floor, 0.055, axis=0),
                "modelled_loss_hi": np.quantile(pred_floor, 0.945, axis=0),
                "modelled_unfloored_usd": np.median(pred_unf, axis=0),
                "observed_loss_usd": obs_floor,
                "observed_unfloored_usd": obs_unf,
            }
        )
        .with_columns(
            (pl.col("modelled_loss_usd") / pl.col("gdp_2025_usd") * 100).alias("modelled_pct_gdp"),
            (pl.col("modelled_loss_lo") / pl.col("gdp_2025_usd") * 100).alias("modelled_pct_gdp_lo"),
            (pl.col("modelled_loss_hi") / pl.col("gdp_2025_usd") * 100).alias("modelled_pct_gdp_hi"),
            (pl.col("modelled_unfloored_usd") / pl.col("gdp_2025_usd") * 100).alias("modelled_unfloored_pct_gdp"),
            (pl.col("observed_loss_usd") / pl.col("gdp_2025_usd") * 100).alias("observed_pct_gdp"),
            (pl.col("observed_unfloored_usd") / pl.col("gdp_2025_usd") * 100).alias("observed_unfloored_pct_gdp"),
        )
        .sort("ISO", "year")
    )
    table.write_csv(OUT / "loss.csv")

    # Return levels per country: empirical over the observed-hazard years; simulated with draws and a normal hazard.
    rows = []
    for c in ix["c"]:
        years = np.unique(base.filter(pl.col("ISO") == c)["year"].to_numpy())
        sub = base.filter(pl.col("ISO") == c)
        emp = table.filter(pl.col("ISO") == c)
        for T in RETURNS:
            q = 1 - 1 / T
            row = {"ISO": c, "return_years": T}
            for label, col_name in (("modelled", "modelled_pct_gdp"), ("observed", "observed_pct_gdp")):
                row[f"empirical_{label}_pct_gdp"] = (
                    float(np.quantile(emp[col_name].to_numpy(), q)) if T <= len(years) else np.nan
                )
            rows.append(row)
        # simulated: each draw, sample (year for exposure, normal hazard z) and sum the country's crops
        exp_by_year = {}
        for y in years:
            s = sub.filter(pl.col("year") == y)
            tt = (
                np.exp(s["ln_trend_full"].to_numpy())
                / 1000.0
                * s["area_ha"].to_numpy()
                * s["trend_price_usd_t"].to_numpy()
            )
            cks = s.select(pl.concat_str("ISO", pl.lit("|"), "crop"))["ISO"].to_numpy()
            exp_by_year[y] = (
                np.array([list(ix["ck"]).index(k) for k in cks]),
                tt / gdp_cy[(iso == c) & (year == y)][0],
            )
        N = 2000
        sim = np.zeros((THIN, N))
        ysim = rng.choice(years, size=(THIN, N))
        hsim = np.clip(rng.standard_normal((THIN, N)), -3.5, 3.5)
        for d in range(THIN):
            for n in range(N):
                idx, e = exp_by_year[ysim[d, n]]
                sim[d, n] = (e * np.maximum(1 - np.exp(b[d, idx] * hsim[d, n]), 0)).sum() * 100
        for T in RETURNS:
            q = np.quantile(sim, 1 - 1 / T, axis=1)
            rows.append(
                {
                    "ISO": c,
                    "return_years": T,
                    "simulated_pct_gdp": float(np.median(q)),
                    "simulated_lo": float(np.quantile(q, 0.055)),
                    "simulated_hi": float(np.quantile(q, 0.945)),
                }
            )
    pl.DataFrame(rows).group_by("ISO", "return_years", maintain_order=True).agg(pl.all().drop_nulls().first()).sort(
        "ISO", "return_years"
    ).write_csv(OUT / "return_levels.csv")
    print(pl.read_csv(OUT / "return_levels.csv"))
    print(
        table.group_by("ISO").agg(
            pl.col("modelled_pct_gdp").mean(),
            pl.col("observed_pct_gdp").mean(),
            pl.col("modelled_unfloored_pct_gdp").mean(),
            pl.col("observed_unfloored_pct_gdp").mean(),
        )
    )


def cereal_check() -> None:
    import zipfile

    name = "Production_Crops_Livestock_E_All_Data_(Normalized).zip"
    with zipfile.ZipFile(Path("data/raw/faostat") / name) as z:
        prod = pl.read_csv(z.read(name.replace(".zip", ".csv")), encoding="utf8-lossy", infer_schema_length=50000)
    areas = {
        "Lao People's Democratic Republic": "LAO",
        "Nepal": "NPL",
        "Zambia": "ZMB",
        "Burkina Faso": "BFA",
        "Costa Rica": "CRI",
        "Morocco": "MAR",
        "India": "IND",
    }
    cereals = (
        prod.filter(
            pl.col("Area").is_in(list(areas)),
            pl.col("Element") == "Production",
            pl.col("Year").is_between(1981, 2023),
            pl.col("Item Code (CPC)").str.strip_chars("'").str.starts_with("011"),
            ~pl.col("Item Code (CPC)").str.contains("F"),
        )
        .with_columns(pl.col("Area").replace_strict(areas).alias("ISO"))
        .group_by("ISO", "Year")
        .agg(pl.col("Value").sum())
        .rename({"Year": "year"})
        .sort("ISO", "year")
    )
    events = (
        load_emdat_events(Path("data"))
        .filter(pl.col("Disaster Type") == "Drought")
        .with_columns(pl.col("date").dt.year().cast(pl.Int64).alias("year"))
        .select("ISO", "year")
        .unique()
        .with_columns(pl.lit(True).alias("emdat_drought"))
    )
    rows = []
    for (_iso,), g in cereals.group_by("ISO"):
        year = g["year"].to_numpy().astype(float)
        ly = np.log(g["Value"].to_numpy())
        s, i, _, _ = theilslopes(ly, year)
        rows.append(g.with_columns(pl.Series("anomaly", ly - (i + s * year))))
    c = (
        pl.concat(rows)
        .join(events, on=["ISO", "year"], how="left")
        .with_columns(pl.col("emdat_drought").fill_null(False))
    )
    summary = (
        c.group_by("ISO", "emdat_drought")
        .agg(pl.col("anomaly").mean().alias("mean_ln_anomaly"), pl.len().alias("years"))
        .sort("ISO", "emdat_drought")
    )
    pooled = c.group_by("emdat_drought").agg(pl.col("anomaly").mean().alias("mean_ln_anomaly"), pl.len().alias("years"))
    summary = pl.concat([summary, pooled.with_columns(pl.lit("ALL").alias("ISO")).select(summary.columns)])
    summary.write_csv(OUT / "cereals.csv")
    print(summary)


if __name__ == "__main__":
    main()
