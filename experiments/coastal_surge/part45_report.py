"""Part 4 and 5 tables from the run outputs: effect on case countries, sea-level-rise table, flags, hand-over CSV."""

import sys

from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

R = Path("results/2026-12-08c-coastal-surge")
SEA = ["KHM", "VNM", "THA", "LAO", "PHL", "MMR", "MYS", "IDN", "TLS"]
pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_cols(14)


def curves(name: str) -> pl.DataFrame:
    d = pl.read_csv(R / name)
    return d.filter(pl.col("quantity").is_in(["expected", "once_in_100"])).select(
        "area", "case", "quantity", musd=pl.col("headline_usd2025") / 1e6
    )


def part4() -> pl.DataFrame:
    base, a = curves("part4_base_curves.csv"), curves("part4_a_curves.csv")
    out = (
        base.join(a, on=["area", "case", "quantity"], suffix="_surge_a")
        .rename({"musd": "musd_current"})
        .with_columns(change=pl.col("musd_surge_a") / pl.col("musd_current") - 1)
        .filter(pl.col("case").is_in(["today (2023)", "SSP2 2030", "SSP2 2050"]))
        .sort("area", "quantity", "case")
    )
    out.write_csv(R / "part4_effect_curves.csv", float_precision=4)
    return out


def table(name: str, quantity: str, case: str = "baseline 2023") -> pl.DataFrame:
    d = pl.read_csv(R / name / "projections.csv", infer_schema_length=None)
    return d.filter((pl.col("variant") == "central") & (pl.col("quantity") == quantity) & (pl.col("case") == case))


def part5() -> pl.DataFrame:
    rows = []
    for area in ("CRI", "sea"):
        no, yes, high = (
            curves(f"part5_{v}_curves.csv").filter(pl.col("area") == area) for v in ("noslr", "slr", "high")
        )
        j = (
            no.join(yes.drop("area"), on=["case", "quantity"], suffix="_slr")
            .join(high.drop("area").rename({"musd": "musd_high"}), on=["case", "quantity"], how="left")
            .rename({"musd": "musd_no_rise"})
            .with_columns(
                rise_effect=pl.col("musd_slr") / pl.col("musd_no_rise") - 1,
                high_end_effect=pl.col("musd_high") / pl.col("musd_no_rise") - 1,
            )
        )
        rows.append(j)
    out = pl.concat(rows).sort("area", "quantity", "case")
    out.write_csv(R / "part5_rise_effect_curves.csv", float_precision=4)
    return out


def part5_tables() -> pl.DataFrame:
    frames = []
    for variant in ("noslr", "slr"):
        d = pl.read_csv(R / f"part5_{variant}_tables" / "projections.csv", infer_schema_length=None)
        frames.append(
            d.filter((pl.col("variant") == "central") & pl.col("quantity").is_in(["events", "loss_b_musd"]))
            .select("case", "ISO", "quantity", "median", "ratio")
            .with_columns(variant=pl.lit(variant))
        )
    both = pl.concat(frames)
    wide = both.pivot(on="variant", index=["case", "ISO", "quantity"], values=["median", "ratio"])
    out = wide.with_columns(rise_effect=pl.col("median_slr") / pl.col("median_noslr") - 1).sort(
        "ISO", "quantity", "case"
    )
    out.write_csv(R / "part5_rise_effect_tables.csv", float_precision=4)
    return out


def handover() -> pl.DataFrame:
    cases = ["baseline 2023", "ssp126 2041-2060", "ssp245 2041-2060", "ssp585 2041-2060"]
    sel = lambda name: pl.read_csv(R / name / "projections.csv", infer_schema_length=None).filter(  # noqa: E731
        (pl.col("variant") == "central")
        & pl.col("quantity").is_in(["loss_b_musd", "events"])
        & pl.col("case").is_in(cases)
        & pl.col("ISO").is_in([*SEA, "sea"])
    )
    base, new = sel("part4_base_tables"), sel("part4_a_tables")
    no, yes = sel("part5_noslr_tables"), sel("part5_slr_tables")
    rise = no.join(yes, on=["case", "ISO", "quantity"], suffix="_slr").select(
        "case", "ISO", "quantity", rise_ratio=pl.col("median_slr") / pl.col("median")
    )
    out = (
        base.select("case", "ISO", "quantity", current_spec=pl.col("median"))
        .join(
            new.select("case", "ISO", "quantity", new_spec=pl.col("median"), new_lb=pl.col("lb"), new_ub=pl.col("ub")),
            on=["case", "ISO", "quantity"],
        )
        .join(rise, on=["case", "ISO", "quantity"])
        .with_columns(new_spec_with_rise=pl.col("new_spec") * pl.col("rise_ratio"))
        .sort("ISO", "quantity", "case")
    )
    out.write_csv(R / "expected_hydro_loss_new_spec.csv", float_precision=4)
    return out


if __name__ == "__main__":
    print(part4())
    print(part5())
    print(part5_tables().filter(pl.col("ISO").is_in(["CRI", "sea"])))
    print(handover())
