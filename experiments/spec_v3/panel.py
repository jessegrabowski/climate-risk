"""
Spec v3 (task 7 Dec): spec v2 with ``tc_rain_log`` standardised within country, as wettest-5-day rain and river flow are.

``build_panel_v3`` is the main-specification panel with the ``tc_rain_log`` column replaced by its within-country z-score
(a country with no spread gets 0). The raw value stays in ``tc_rain_raw``, and each country's mean and sd of the raw value are
kept in ``tc_rain_center`` and ``tc_rain_scale`` (scale infinite where there is no spread), so a shifted raw value can be put on
the fitted scale: ``z = (raw - center) / scale``.
"""

import sys

from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "main_spec"))
sys.path.insert(0, str(HERE.parent / "hazard_frequency"))

from model import within_country_z
from spec import TC_RAIN, build_panel

RAW, CENTER, SCALE = "tc_rain_raw", "tc_rain_center", "tc_rain_scale"
FITS = Path("data/idata/spec-v3")
RESULTS = Path("results/2026-12-07-spec-v3")


def build_panel_v3(panel: pl.DataFrame | None = None) -> pl.DataFrame:
    panel = build_panel() if panel is None else panel
    with_stats = panel.with_columns(
        pl.col(TC_RAIN).alias(RAW),
        pl.col(TC_RAIN).mean().over("ISO").alias(CENTER),
        pl.when(pl.col(TC_RAIN).std().over("ISO") > 0)
        .then(pl.col(TC_RAIN).std().over("ISO"))
        .otherwise(float("inf"))
        .alias(SCALE),
    )
    return within_country_z(with_stats, [TC_RAIN])
