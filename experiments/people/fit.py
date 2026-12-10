"""
Task 7 Dec, step 2: global fits of the people series. ``pixi run python experiments/people/fit.py deaths|affected [size|chance]``
(default: size, then chance). Same sampler settings as the dollar fits (4 chains x 2000 draws, target_accept 0.99 for the size part).
"""

import sys

from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import people_model as m

sys.path.insert(0, str(HERE.parent / "hazard_frequency"))
from run import SAMPLE_KWARGS

from climate_risk.sample import sample_or_load


def main() -> None:
    series = sys.argv[1]
    parts = sys.argv[2:] or ["size", "chance"]
    panel = m.load_panel()
    m.FITS.mkdir(parents=True, exist_ok=True)
    if "size" in parts:
        model = m.size_model(panel, series)
        print(series, "size rows", model.coords["obs_id"].__len__(), flush=True)
        sample_or_load(str(m.FITS / f"{series}_size.nc"), model=model, sample_kwargs=m.size_kwargs(model, series))
        print("done", series, "size", flush=True)
    if "chance" in parts:
        model = m.chance_model(panel, series)
        sample_or_load(str(m.FITS / f"{series}_chance_b.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
        print("done", series, "chance", flush=True)


if __name__ == "__main__":
    main()
