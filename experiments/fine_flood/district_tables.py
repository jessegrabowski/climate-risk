"""
District stage 1 tables and maps (task 9 Dec b, part 1): national expected yearly loss spread over districts by the
population key (K0, the default after test (a)).

National hydro loss: ``results/2026-11-30-large-losses/scenarios/projections.csv`` (quantity ``loss_b_musd``, variant
``central``: expected yearly loss, million US$, 2023 population, income and recording held fixed, weather change only; 89%
range of the simulated expectation). Cases: baseline 2023 and, as lower / central / higher warming, SSP1-2.6, SSP2-4.5
and SSP5-8.5 in 2041-2060. Flood-only total = hydro total x shrunk flood share (``flood_share.py``); sensitivity = the whole
hydro total. 89% range: 4,000 draws of a lognormal matched to the total's median and range times the bootstrap draws of
the flood share (independent). District share = population (GHS-POP 2020) / country population; the share is not uncertain
here, so a district's range is its share times the national range.

Usage: ``pixi run python experiments/fine_flood/district_tables.py [totals.csv] [--shares-only]``. The national total is the one input
(``totals.csv`` in the ``projections.csv`` format; default the 30 Nov table, whose ``loss_b_musd`` equals the ``current_spec`` column of
``results/2026-12-08c-coastal-surge/expected_hydro_loss_new_spec.csv`` (checked 9 Dec, all 40 rows identical): the current main spec and the only
national total shown, by Jan's decision of 9 Dec; the surge-model totals are a sensitivity in the note only). ``--shares-only`` writes ``district_shares.csv`` (district population share of its
country, the key) and stops, so shares never depend on a total.
Output: results/2026-12-08-fine-flood/district_loss_<ISO>.csv (nine files) and district_loss_map_<ISO>.png
"""

import sys

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "experiments/spatial_hazard")

import space_time as st

from climate_risk.config.registry import load_place, resolve_isos

FOOT = Path("data/processed/fine_flood")
RES = Path("results/2026-12-08-fine-flood")
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
PROJECTIONS = Path(
    ARGS[0] if ARGS else "results/2026-11-30-large-losses/scenarios/projections.csv"
)  # the national total is this one input
SHARES_ONLY = "--shares-only" in sys.argv  # write district_shares.csv only; no money figures
CASES = {
    "baseline_2023": "baseline 2023",
    "lower_ssp126_2041_60": "ssp126 2041-2060",
    "central_ssp245_2041_60": "ssp245 2041-2060",
    "higher_ssp585_2041_60": "ssp585 2041-2060",
}
Z89 = 1.598
DRAWS = 4000
SEED = 20261209


def national(iso: str, case: str) -> tuple[float, float, float]:
    """Median and 89% range of expected yearly hydro loss (million US$)."""
    table = pd.read_csv(PROJECTIONS)
    row = table[
        (table.ISO == iso) & (table.case == case) & (table.variant == "central") & (table.quantity == "loss_b_musd")
    ]
    assert len(row) == 1, (iso, case, len(row))
    r = row.iloc[0]
    return float(r["median"]), float(r["lb"]), float(r["ub"])


def main() -> None:
    isos = tuple(resolve_isos(load_place("sea")))
    geo = st.build_geography(isos)
    atoms = geo["atoms"].reset_index(drop=True)
    base = pd.read_parquet(FOOT / "sea_atoms_pop.parquet")
    assert (base["gid"].to_numpy() == atoms["gid"].to_numpy()).all()
    atoms["pop2020"] = base["pop2020"].to_numpy()
    atoms["name"] = atoms["name"] if "name" in atoms.columns else atoms["gid"]
    atoms["pop_share"] = atoms["pop2020"] / atoms.groupby("iso")["pop2020"].transform("sum")
    atoms[["gid", "iso", "name", "area_km2", "pop2020", "pop_share"]].to_csv(RES / "district_shares.csv", index=False)
    if SHARES_ONLY:
        print("wrote district_shares.csv", len(atoms), "districts")
        return
    shares = pd.read_csv(RES / "flood_share.csv").set_index("ISO")
    share_draws = np.load(FOOT / "flood_share_draws.npz")
    rng = np.random.default_rng(SEED)
    summary = []
    for iso in isos:
        sub = atoms[atoms["iso"] == iso].copy()
        sub["pop_share"] = sub["pop2020"] / sub["pop2020"].sum()
        out = sub[["gid", "name", "area_km2", "pop2020", "pop_share"]].copy()
        for key, case in CASES.items():
            median, lb, ub = national(iso, case)
            sigma = (np.log(ub) - np.log(lb)) / (2 * Z89) if ub > lb > 0 else 0.0
            total = np.exp(np.log(median) + sigma * rng.standard_normal(DRAWS))
            flood = total * rng.choice(share_draws[iso], size=DRAWS)
            f_med, f_lb, f_ub = np.quantile(flood, [0.5, 0.055, 0.945])
            out[f"flood_{key}_median_musd"] = out["pop_share"] * f_med
            out[f"flood_{key}_lb_musd"] = out["pop_share"] * f_lb
            out[f"flood_{key}_ub_musd"] = out["pop_share"] * f_ub
            out[f"hydro_{key}_median_musd"] = out["pop_share"] * median
            summary.append(
                {
                    "ISO": iso,
                    "case": key,
                    "hydro_total_musd": median,
                    "flood_share": shares.loc[iso, "shrunk_share_k10"],
                    "flood_total_median_musd": f_med,
                    "flood_total_lb_musd": f_lb,
                    "flood_total_ub_musd": f_ub,
                }
            )
        out.to_csv(RES / f"district_loss_{iso}.csv", index=False)

        frame = gpd.GeoDataFrame(
            sub.join(out.drop(columns=sub.columns.intersection(out.columns))), geometry="geometry", crs=atoms.crs
        )
        frame["loss"] = out["flood_baseline_2023_median_musd"].to_numpy()
        fig, ax = plt.subplots(figsize=(6.5, 7))
        frame.plot(
            column="loss",
            cmap="YlOrRd",
            legend=True,
            ax=ax,
            edgecolor="0.7",
            linewidth=0.1,
            legend_kwds={"label": "Expected yearly flood loss, million US$ (population key)", "shrink": 0.6},
        )
        row = shares.loc[iso]
        ax.set_title(
            f"{iso}: flood loss {summary[-4]['flood_total_median_musd']:.0f} million US$ a year "
            f"(89% {summary[-4]['flood_total_lb_musd']:.0f} to {summary[-4]['flood_total_ub_musd']:.0f}),\n"
            f"hydro total x flood share {row['shrunk_share_k10']:.2f}; spread by population only",
            fontsize=8,
        )
        ax.set_axis_off()
        fig.savefig(RES / f"district_loss_map_{iso}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    pd.DataFrame(summary).to_csv(RES / "district_loss_national.csv", index=False)
    print(pd.DataFrame(summary).query("case == 'baseline_2023'").round(1).to_string(index=False))


if __name__ == "__main__":
    main()
