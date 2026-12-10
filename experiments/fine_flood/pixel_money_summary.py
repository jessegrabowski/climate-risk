"""
Pixel-level money summary for LAO, KHM, VNM, THA (9 Dec 2026): flood loss = national flood total x district share x pixel share.

The national flood total comes from ``results/2026-12-08-fine-flood/district_loss_national.csv`` (current main spec, median; swappable: rerun
``district_tables.py`` with another totals file, then this script). District share = population key (``district_shares.csv``); pixel share =
``loss_share_in_district`` from ``pixel_exposure.py``. Reports concentration, not pixel-level money files (money = total x two shares).
Usage: ``systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 pixi run python experiments/fine_flood/pixel_money_summary.py``
Output: results/2026-12-08-fine-flood/pixel_money_summary.csv
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk.data.gadm import load_units_in_country

OUT = Path("data/processed/fine_flood")


def top_share(loss: np.ndarray, frac: float) -> float:
    s = np.sort(loss)[::-1]
    return float(s[: max(1, int(frac * len(s)))].sum() / s.sum())


def main() -> None:
    nat = pd.read_csv(c.RESULTS / "district_loss_national.csv")
    shares = pd.read_csv(c.RESULTS / "district_shares.csv").set_index("gid")
    rows = []
    for iso in ("LAO", "KHM", "VNM", "THA"):
        e = np.load(OUT / f"pixel_exposure_{iso.lower()}.npz")
        district, people, share = e["district"], e["population"], e["loss_share_in_district"]
        idx = np.load(OUT / f"pixel_index_{iso.lower()}.npz")["index"]
        adm2 = load_units_in_country(iso, 2, c.CACHE)
        dshare = np.concatenate([[0.0], shares["pop_share"].reindex(adm2["gid"].to_numpy()).to_numpy()])
        ok = (district > 0) & (people > 0)
        pshare = (dshare[district] * share)[ok].astype("float64")
        pp = people[ok].astype("float64")
        ix = idx[ok].astype("float64")
        for case in ("baseline_2023", "central_ssp245_2041_60"):
            total = float(nat[(nat.ISO == iso) & (nat.case == case)].flood_total_median_musd.iloc[0])
            loss = total * pshare
            per_person = loss * 1e6 / pp  # US$ per person per year
            rows.append(
                dict(
                    ISO=iso,
                    case=case,
                    flood_total_musd=total,
                    sum_check=loss.sum() / total,
                    populated_pixels=int(ok.sum()),
                    top1pct_pixels_loss_share=top_share(loss, 0.01),
                    top10pct_pixels_loss_share=top_share(loss, 0.10),
                    pop_only_top10pct_loss_share=top_share(pp, 0.10),
                    max_pixel_loss_usd=float(loss.max() * 1e6),
                    median_usd_per_person=float(np.median(per_person)),
                    p90_over_p10_usd_per_person=float(np.percentile(per_person, 90) / np.percentile(per_person, 10)),
                    pop_share_index_above_2=float(pp[ix > 2].sum() / pp.sum()),
                )
            )
        print(iso, "done")
    pd.DataFrame(rows).to_csv(c.RESULTS / "pixel_money_summary.csv", index=False)


if __name__ == "__main__":
    main()
