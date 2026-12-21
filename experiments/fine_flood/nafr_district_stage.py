"""
District stage for North Africa and Iberia (10 Dec 2026): district population shares (GHS-POP 2020 summed over each GADM level-2 district; the
key K0) written to results/2026-12-08-fine-flood/district_shares_nafr.csv. Separate file so the South-East Asia ``district_shares.csv`` is never touched.
Population per district = sum of GHS-POP cells whose centre falls in the district (cells touching a boundary go to the last district drawn);
the country total is rescaled to the sum over cells inside the country's districts, so shares sum to 1 per country.
Flood share: ``flood_share.py --region nafr`` (shrunk toward this region's own mean). National total: not here (see ``run-country``).
Usage: ``pixi run python -I experiments/fine_flood/nafr_district_stage.py [nafr|outlook]``
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from rasterio.features import rasterize
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk.data.gadm import load_units_in_country
from climate_risk.data.ghsl import population_raster

REGION = (
    sys.argv[1] if len(sys.argv) > 1 else "nafr"
)  # "outlook": the other countries of the Country Disaster Outlook (21 Dec)
ISOS = {
    "nafr": ["MAR", "DZA", "TUN", "LBY", "EGY", "SDN", "ESP", "PRT"],
    "outlook": ["IND", "PAK", "TCD", "BFA", "BDI"],
}[REGION]


def main() -> None:
    uri = population_raster(2020, c.CACHE)
    rows = []
    with rasterio.open(uri) as src:
        for iso in ISOS:
            adm2 = load_units_in_country(iso, c.district_level(iso), c.CACHE).reset_index(drop=True)
            adm2 = adm2[adm2.geometry.notna() & ~adm2.geometry.is_empty].reset_index(
                drop=True
            )  # a few districts have no geometry in GADM
            w, s, e, n = adm2.total_bounds
            window = from_bounds(w - 0.05, s - 0.05, e + 0.05, n + 0.05, src.transform).round_offsets().round_lengths()
            pop = src.read(1, window=window, masked=True).filled(0).astype("float64")
            transform = src.window_transform(window)
            ids = rasterize(
                [(g, i + 1) for i, g in enumerate(adm2.geometry)],
                out_shape=pop.shape,
                transform=transform,
                fill=0,
                dtype="int32",
            )
            tot = np.bincount(ids.ravel(), weights=pop.ravel(), minlength=len(adm2) + 1)[1:]
            share = tot / tot.sum() if tot.sum() > 0 else np.full(len(adm2), 1 / len(adm2))
            name = adm2["name"] if "name" in adm2.columns else adm2["gid"]
            rows.append(
                pd.DataFrame(
                    dict(
                        gid=adm2["gid"].to_numpy(),
                        iso=iso,
                        name=np.asarray(name),
                        area_km2=np.nan,
                        pop2020=tot,
                        pop_share=share,
                    )
                )
            )
            print(
                iso,
                "districts",
                len(adm2),
                "people",
                int(tot.sum()),
                "districts with no cell centre",
                int((tot <= 0).sum()),
                flush=True,
            )
    pd.concat(rows).to_csv(c.RESULTS / f"district_shares_{REGION}.csv", index=False)


if __name__ == "__main__":
    main()
