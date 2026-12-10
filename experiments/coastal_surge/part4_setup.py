"""
Part 4/5 set-up: points the frozen main-specification code at a surge variant of the fits.

``setup("a")`` adds the Part 3 term (a: surge_max_z, c: ln_pop_below_water) and the has_lecz indicator to the
frequency and damage covariate lists *in place* (so ``unpriced``, ``size_tail`` and ``project`` see them), replaces the
panel builder by the surge panel and moves ``IDATA`` to ``data/idata/coastal_surge/main_<key>``. The Part 3 fits are
linked in as that folder's ``frequency_main.nc`` and ``damage_main.nc``. Nothing in ``climate_risk`` or the
frozen fits is modified; call it before importing ``unpriced``, ``size_tail`` or ``project``.
"""

import sys

from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "main_spec"))
sys.path.insert(0, str(HERE.parent / "scenarios"))

TERM = {
    "a": "surge_max_z",
    "c": "ln_pop_below_water",
    "n": "surge_max_z",
    "p": "surge_max_z",
}  # p: a permuted over years within country (placebo term)  # n: a, no has_lecz in the damage side
STORE = Path("data/idata/coastal_surge")


def setup(key: str):
    import part3
    import spec

    term = TERM[key]
    source = "a" if key in ("n", "p") else key
    for features in (spec.FREQUENCY, spec.DAMAGE):
        if term not in features:
            features.extend([term] if (key == "n" and features is spec.DAMAGE) else [term, part3.INDICATOR])
    spec.build_panel = permuted_panel(part3) if key == "p" else part3.build_surge_panel
    folder = STORE / f"main_{key}"
    folder.mkdir(parents=True, exist_ok=True)
    for kind, source in (("frequency", f"counts_{source}_{term}.nc"), ("damage", f"damage_{source}_{term}.nc")):
        link = folder / f"{kind}_main.nc"
        if not link.exists():
            link.symlink_to((STORE / source).resolve())
    spec.IDATA = folder
    return spec, term


def permuted_panel(part3):
    """The surge panel with ``surge_max_z`` shuffled over the years within each country (placebo covariate, seed 1)."""
    import numpy as np
    import polars as pl

    def build() -> pl.DataFrame:
        panel = part3.build_surge_panel()
        rng = np.random.default_rng(1)
        frames = []
        for _, frame in panel.partition_by("ISO", as_dict=True).items():
            values = frame["surge_max_z"].to_numpy().copy()
            rng.shuffle(values)
            frames.append(frame.with_columns(surge_max_z=pl.Series(values)))
        return pl.concat(frames).sort("ISO", "year")

    return build
