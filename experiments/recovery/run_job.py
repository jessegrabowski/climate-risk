"""
One recovery job (one simulated dataset, one fit); writes ``results/2026-12-02b-prior-recovery/jobs/<job>.csv`` and skips
jobs already done, so the exercise can be stopped and resumed.

    size_main_<k>       size model, truth k of 20, main settings (hand-chosen starts)
    size_random_<k>     the same dataset refitted with default random starts (k in 0, 5, 10, 15, 19)
    count_main_<k>      count model, truth k of 20
    count_null_<k>      count model, hazard slopes 0, year effect kept (k in 0..4)
    count_trend_<k>     count model, year effect replaced by a smooth CO2-shaped trend
    count_noyear_<k>    count model, year effect 0

Usage: ``pixi run python experiments/recovery/run_job.py <job> [<job> ...]``
"""

import sys

from pathlib import Path

import common as c
import numpy as np
import polars as pl

from climate_risk.data_functions.combine_data import build_time_series

TARGETED = {"null": 5, "trend": 5, "noyear": 5}
RANDOM_START = (0, 5, 10, 15, 19)


def co2_shape(years: np.ndarray) -> np.ndarray:
    """A smooth, rising common trend shaped like atmospheric CO2, 0 in the first year and 1 in the last."""
    series = build_time_series(Path("data")).to_pandas().set_index("date")["co2"]
    series.index = series.index.year
    values = series.reindex(years).interpolate().to_numpy()
    return (values - values[0]) / (values[-1] - values[0])


def run(job: str) -> None:
    path = c.JOBS / f"{job}.csv"
    if path.exists():
        print("skip", job, flush=True)
        return
    kind, mode, k = job.split("_")[0], job.split("_")[1], int(job.split("_")[2])
    seed = 1000 * (1 if kind == "size" else 2) + k
    rng = np.random.default_rng(seed)
    label = {"job": job, "model": kind, "scenario": mode, "dataset": k}
    extra = {}
    if kind == "size":
        index = c.pick_truths("size")[k]
        truth = c.truth_of("size", index)
        panel = c.simulate_size(rng, truth)
        idata, seconds = c.timed(c.fit_size, panel, mode == "random")
    else:
        pool = c.pick_truths("count")
        index = pool[k] if mode == "main" else pool[[2, 6, 10, 14, 18][k]]
        truth = c.truth_of("count", index)
        if mode == "null":
            truth["beta"] = truth["beta"].copy()
            for f in c.d.HAZARDS:
                truth["beta"][c.d.LINEAR.index(f)] = 0.0
        elif mode == "trend":
            design = c.d.counts_design()[0]
            amplitude = max(abs(float(truth["year_effect"][-1])), 0.5)
            truth["year_effect"] = amplitude * co2_shape(design.years)
            extra["trend_amplitude"] = amplitude
        elif mode == "noyear":
            truth["year_effect"] = np.zeros_like(truth["year_effect"])
            truth["year_effect_sd"] = 0.0
        panel = c.simulate_counts(rng, truth)
        idata, seconds = c.timed(c.fit_counts, panel)
    table = c.summarise(kind, idata, truth, label)
    info = c.diagnostics(idata)
    info |= {"seconds": seconds, "truth_draw": index} | extra
    if kind == "size":
        info["chain_skew_means"] = ";".join(f"{v:.2f}" for v in idata["posterior"]["skew"].mean("draw").to_numpy())
        info["chain_loc_means"] = ";".join(
            f"{v:.2f}" for v in idata["posterior"]["country_effect_loc"].mean("draw").to_numpy()
        )
    if mode == "trend":
        design = c.d.counts_design()[0]
        post = idata["posterior"]["year_effect"].stack(s=("chain", "draw")).transpose("s", "year").to_numpy()
        bounds = np.array([c.hdi(post[:, j]) for j in range(post.shape[1])])
        inside = (truth["year_effect"] >= bounds[:, 0]) & (truth["year_effect"] <= bounds[:, 1])
        info["year_effect_years_covered"] = float(inside.mean())
        info["year_effect_last_truth"] = float(truth["year_effect"][-1])
        info["year_effect_last_mean"] = float(post[:, -1].mean())
    if mode == "noyear":
        post = idata["posterior"]["year_effect_sd"].to_numpy().ravel()
        info["year_effect_sd_mean"] = float(post.mean())
        info["year_effect_sd_upper89"] = float(np.quantile(post, 0.945))
        info["year_effect_last_abs_mean"] = float(
            np.abs(idata["posterior"]["year_effect"].isel(year=-1).to_numpy()).mean()
        )
    table = table.with_columns(*[pl.lit(v).alias(key) for key, v in info.items()])
    c.JOBS.mkdir(parents=True, exist_ok=True)
    table.write_csv(path, float_precision=5)
    print("done", job, {k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in info.items()}, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)
