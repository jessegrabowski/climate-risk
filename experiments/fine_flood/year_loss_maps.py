"""
Year-selectable expected-loss maps for LAO, KHM, VNM, THA (9 Dec 2026 night).

    pixi run python -I experiments/fine_flood/year_loss_maps.py --years 2030 2045 2055 --ssp 2 [--baseline]

The national total for year Y and SSP N is the artifact's own number: the headline expected yearly loss (million 2025 US$) of
``pixi run run-country <ISO3> --year Y --ssp N`` (``experiments/fiscal/curves.py``, spec v2, the 2 Dec damage curves), read from
``results/runs/<ISO3>/<time>/curve.csv`` (the latest run whose run.json has that year and SSP; the script stops if a run is missing). It
includes that year's population, income (GDP) and climate: climate window Y-9 to Y+10, held at 2081-2100 after 2090 (``climate_years.case_for``).
Different from the earlier weather-only 2041-2060 maps. Flood total = hydro total x the shrunk flood share (``flood_share.csv``, k=10); the range
shown in the tables is the per-draw 89% range of the hydro curve times the same share (shares not resampled). District share = population key;
pixel share = ``pixel_exposure.py``. Only the total changes with the year. Surge damage stays in the storm share.
The flood-chance (hazard) maps are historical and are not scaled by year.

Check: for LAO the 2030 SSP2 headline equals the stored artifact curves (``results/2026-12-02c-priors-baseline/curves-2026-12-02c.csv``).
Output: results/2026-12-08-fine-flood/year-totals.csv, year-district-<ISO>-<Y>-ssp<N>.csv, year-loss-map-all.png (one colour scale per country across the years)
"""

import argparse
import json
import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from absolute_probability_maps import shrink

from climate_risk.data.gadm import load_units_in_country

OUT = Path("data/processed/fine_flood")
RUNS = Path("results/runs")
ISOS = (
    "LAO",
    "KHM",
    "VNM",
    "THA",
)  # default; --countries MMR MYS PHL IDN TLS for the stage 3 set (multi-block countries are drawn from all their blocks)
STAGE3_NOTE = False


def window(year: int) -> str:
    return "2081-2100 (held)" if year > 2090 else f"{year - 9}-{year + 10}"


def run_value(iso: str, year: int | None, ssp: int | None):
    """(folder, headline, lb, ub, gdp) of the expected yearly loss, US$ 2025, from the latest matching run; year None = today (2023)."""
    best = None
    for folder in sorted((RUNS / iso).glob("*")):
        meta, curve = folder / "run.json", folder / "curve.csv"
        if not meta.exists() or not curve.exists():
            continue
        j = json.loads(meta.read_text())
        if year is not None and (j.get("year"), j.get("ssp")) != (year, ssp):
            continue
        table = pd.read_csv(curve)
        if "headline_usd2025" not in table.columns or ("spec" in table.columns and set(table.spec) != {"v2"}):
            continue  # older curve tables (spec v1) are not the current artifact
        is_today = table.case.str.startswith("today")
        row = table[(table.quantity == "expected") & (is_today if year is None else ~is_today)]
        if len(row) == 1 and (best is None or folder.name > best[0]):
            r = row.iloc[0]
            best = (
                folder.name,
                float(r.headline_usd2025),
                float(r.perdraw_lb_usd2025),
                float(r.perdraw_ub_usd2025),
                float(r.gdp_usd2025),
            )
    if best is None:
        raise SystemExit(
            f"no run-country result for {iso} year={year} ssp={ssp}: run `pixi run run-country {iso} --year {year} --ssp {ssp}` first"
        )
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2030, 2045, 2055])
    ap.add_argument("--ssp", type=int, default=2)
    ap.add_argument("--countries", nargs="+", default=list(ISOS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--baseline", action="store_true", help="also show today (2023)")
    args = ap.parse_args()
    isos = tuple(args.countries)
    boxes = json.load(open(OUT / "country_boxes.json"))
    cases = ([(None, None)] if args.baseline else []) + [(y, args.ssp) for y in args.years]
    share = pd.concat(
        [pd.read_csv(c.RESULTS / n) for n in ("flood_share.csv", "flood_share_nafr.csv") if (c.RESULTS / n).exists()]
    ).set_index("ISO")["shrunk_share_k10"]
    pops = pd.concat(
        [
            pd.read_csv(c.RESULTS / n)
            for n in ("district_shares.csv", "district_shares_nafr.csv")
            if (c.RESULTS / n).exists()
        ]
    ).set_index("gid")["pop_share"]
    rows = []
    for iso in isos:
        for y, s in cases:
            folder, hydro, lo, hi, gdp = run_value(iso, y, s)
            rows.append(
                dict(
                    ISO=iso,
                    year=2023 if y is None else y,
                    ssp=s,
                    window="observed weather 2023" if y is None else window(y),
                    hydro_musd=hydro / 1e6,
                    flood_share=share[iso],
                    flood_musd=hydro * share[iso] / 1e6,
                    flood_lb_musd=lo * share[iso] / 1e6,
                    flood_ub_musd=hi * share[iso] / 1e6,
                    gdp_musd=gdp / 1e6,
                    flood_pct_gdp=hydro * share[iso] / gdp * 100,
                    run=folder,
                    unit="million 2025 US$ per year, includes that year's GDP, population and income",
                )
            )
    tot = pd.DataFrame(rows)
    tot.to_csv(c.RESULTS / f"year-totals{args.tag}.csv", index=False)
    ref_all = pd.read_csv("results/2026-12-02c-priors-baseline/curves-2026-12-02c.csv")
    for (
        iso
    ) in isos:  # check every country that is in the artifact's stored table (LAO, MAR among ours) against it, year 2030
        t30 = tot[(tot.ISO == iso) & (tot.year == 2030)]
        ref = ref_all[(ref_all.area == iso) & (ref_all.case == "SSP2 2030") & (ref_all.quantity == "expected")]
        if len(t30) and len(ref):
            r0 = float(ref.headline_usd2025.iloc[0]) / 1e6
            print(
                iso,
                "2030 SSP2: map hydro total",
                round(float(t30.hydro_musd.iloc[0]), 4),
                "artifact",
                round(r0, 4),
                "equal:",
                bool(abs(t30.hydro_musd.iloc[0] - r0) < 1e-6 * r0),
                flush=True,
            )
    fig, axes = plt.subplots(len(cases), len(isos), figsize=(4.5 * len(isos), 5.5 * len(cases)))
    axes = np.atleast_2d(axes)
    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_under("#f2f2f2")
    for j, iso in enumerate(isos):
        units = [u for u in boxes if u == iso or u.startswith(iso + "_")]
        adm2 = load_units_in_country(iso, c.district_level(iso), c.CACHE)
        dshare = np.concatenate([[0.0], pops.reindex(adm2["gid"].to_numpy()).to_numpy()])
        bases, extents = [], []
        for u in units:
            e = np.load(OUT / f"pixel_exposure_{u.lower()}.npz")
            district, pshare = e["district"], e["loss_share_in_district"]
            ox, oy = e["origin"]
            lat = oy - (np.arange(district.shape[0]) + 0.5) * c.STEP
            area = ((c.STEP * 111.32) ** 2 * np.cos(np.radians(lat))).astype("float32")[:, None]
            b = (dshare[district] * pshare / area).astype("float32")
            b[district == 0] = np.nan
            bases.append(b)
            extents.append((ox, ox + district.shape[1] * c.STEP, oy - district.shape[0] * c.STEP, oy))
            del district, pshare
        xlim = (min(x[0] for x in extents), max(x[1] for x in extents))
        ylim = (min(x[2] for x in extents), max(x[3] for x in extents))
        sub = tot[tot.ISO == iso].reset_index(drop=True)
        dens = [[shrink(b * float(r.flood_musd) * 1e6) for b in bases] for _, r in sub.iterrows()]
        top = max(float(np.nanquantile(d[np.isfinite(d) & (d > 0)], 0.999)) for ds in dens for d in ds)
        vmax = float(10 ** np.ceil(np.log10(top)))
        norm = LogNorm(vmin=vmax * 1e-5, vmax=vmax)
        for i, (_, r) in enumerate(sub.iterrows()):
            ax = axes[i, j]
            for d, ext in zip(dens[i], extents):
                img = ax.imshow(d, cmap=cmap, norm=norm, extent=ext, interpolation="nearest")
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            label = "today (2023)" if r.ssp != r.ssp else f"{int(r.year)}, SSP{int(r.ssp)}"
            ax.set_title(
                f"{iso}: {label}; climate window {r.window}\nflood total US$ {r.flood_musd:,.0f} million per year ({r.flood_pct_gdp:.2f}% of GDP)",
                fontsize=8,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if i == len(sub) - 1:
                cb = fig.colorbar(
                    img, ax=axes[:, j], shrink=0.5, extend="both", pad=0.01, orientation="horizontal", aspect=30
                )
                cb.set_label(f"{iso}: US$ per km2 per year (log, same for all years)", fontsize=8)
            dd = pd.DataFrame(dict(gid=adm2["gid"].to_numpy(), pop_share=dshare[1:]))
            dd["flood_median_musd"] = dd.pop_share * float(r.flood_musd)
            dd["flood_lb_musd"] = dd.pop_share * float(r.flood_lb_musd)
            dd["flood_ub_musd"] = dd.pop_share * float(r.flood_ub_musd)
            dd.to_csv(
                c.RESULTS
                / f"year-district-{iso}{args.tag}-{int(r.year)}-ssp{'0' if r.ssp != r.ssp else int(r.ssp)}.csv",
                index=False,
            )
        # one image per country for the Country Outlook (10 Dec): today, 2030, 2045, 2055, own colour scale across the years
        fig1, ax1 = plt.subplots(1, len(sub), figsize=(4.6 * len(sub), 5.6), squeeze=False)
        for i, (_, r) in enumerate(sub.iterrows()):
            for d, ext in zip(dens[i], extents):
                im1 = ax1[0, i].imshow(d, cmap=cmap, norm=norm, extent=ext, interpolation="nearest")
            ax1[0, i].set_xlim(xlim)
            ax1[0, i].set_ylim(ylim)
            ax1[0, i].set_xticks([])
            ax1[0, i].set_yticks([])
            lab = "today (2023)" if r.ssp != r.ssp else f"{int(r.year)}, SSP2"
            ax1[0, i].set_title(
                f"{lab}\nUS$ {r.flood_musd:,.0f} million per year ({r.flood_pct_gdp:.2f}% of GDP)", fontsize=9
            )
        cb1 = fig1.colorbar(im1, ax=ax1[0, :], shrink=0.6, extend="both", orientation="horizontal", pad=0.04, aspect=35)
        cb1.set_label("expected flood loss, US$ per km2 per year (log scale, same in every panel)", fontsize=8)
        fig1.suptitle(
            f"{iso}: expected annual flood loss density at 250 m. National total from the outlook's damage curves (2025 US$, includes each year's GDP, population and income); "
            "shared between districts by population and within districts by population and terrain. Not a hazard map.",
            fontsize=8,
        )
        fig1.savefig(c.RESULTS / "outlook-assets" / f"loss_{iso}.png", dpi=110, bbox_inches="tight")
        plt.close(fig1)
        print(iso, "done", flush=True)
    fig.suptitle(
        "Expected annual flood loss density, 250 m (US\\$ per km2 per year), national total from the outlook artifact's damage curves: includes each year's GDP, population and income (2025 US\\$); "
        "climate window Y-9 to Y+10. Flood = hydro x shrunk flood share. Shares (district population, pixel) do not change with the year. Surge damage is in the storm share. "
        "Vietnam delta/coastal terrain weak (AUC about 0.65); people on a 1 km grid. One colour scale per country across years.",
        fontsize=9,
    )
    fig.savefig(c.RESULTS / f"year-loss-map-all{args.tag}.png", dpi=100, bbox_inches="tight")


if __name__ == "__main__":
    main()
