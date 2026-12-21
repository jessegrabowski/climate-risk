"""
Flood map layers for the Country Disaster Outlook page (draft, 21 Dec 2026).

    pixi run python -I experiments/multi/flood_map_export.py VNM MAR

Reads results that already exist (no model run): the 250 m share of each district's loss (``pixel_exposure_<iso>.npz``), the district population
shares, the flood share of losses (global version, flood_share_global.py), and, for countries that pass the map gate, the yearly flood chance. The pattern does not change with the year,
so the page gets one share-per-km2 layer and multiplies it by the flood total of the chosen year and warming case. That total is the Damage tab's
expected yearly loss times the flood share, so the two tabs always agree.

Output, in results/2026-12-08-artifact/data/: ``map_<iso>.json`` (two small images as text, district table, settings) and ``maps.json`` (which countries
have a map). The first image holds the share per km2 (red channel, log scale) and the district number (green and blue channels); the second holds
the flood chance (red, log scale) and the class (green). Countries stored in blocks (India) are joined here. Never commit the output (EM-DAT, GADM derived).
"""

import base64
import io
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fine_flood"))
import common as c

from map_gate import LOW_CHANCE, NOTES

from climate_risk.data.gadm import load_units_in_country

GRID = Path("data/processed/fine_flood")
OUT = Path("results/2026-12-08-artifact/data")
LONGEST = 1400  # drawn size of the longer side, in cells
DECADES = 6.0  # the share layer covers this many powers of ten below its largest value
CHANCE_TOP = 0.5


def blocks(a: np.ndarray, f: int) -> np.ndarray:
    """Sum over f x f blocks; the grid is padded so that no edge cell is lost."""
    ny, nx = (-a.shape[0] % f), (-a.shape[1] % f)
    a = np.pad(a, ((0, ny), (0, nx)))
    return a.reshape(a.shape[0] // f, f, a.shape[1] // f, f).sum(axis=(1, 3), dtype="float64")


def png(*channels: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.dstack(channels).astype("uint8"), "RGB").save(buffer, "PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode()


UNITS = {"IND": ["IND_U0", "IND_U1", "IND_U2", "IND_U3"]}  # countries whose grid is stored in blocks
CHANCE_TAG = {"IND": "_outlook", "PAK": "_outlook", "TCD": "_outlook_tcd"}
FEW_EVENTS, FEW_ERROR = 20, 0.34  # typical error of the flood share with 6 to 20 events (flood_share_rule_test.py)


def both(name: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(c.RESULTS / f"{name}{tail}.csv") for tail in ("", "_nafr", "_outlook")])


def layout(iso: str) -> tuple[list[tuple[str, int, int]], int, int, float]:
    """Blocks of a country with their row and column on one common grid, that grid's size and its northern edge."""
    parts = []
    for unit in UNITS.get(iso, [iso]):
        z = np.load(GRID / f"pixel_exposure_{unit.lower()}.npz")
        parts.append((unit, *(float(v) for v in z["origin"]), *z["district"].shape))
    west, north = min(p[1] for p in parts), max(p[2] for p in parts)
    placed = [(p[0], round((north - p[2]) / c.STEP), round((p[1] - west) / c.STEP)) for p in parts]
    height = max(r + p[3] for (_, r, _), p in zip(placed, parts, strict=True))
    width = max(q + p[4] for (_, _, q), p in zip(placed, parts, strict=True))
    return placed, height, width, north


def export(iso: str) -> dict:
    placed, height, width, lat = layout(iso)
    units = load_units_in_country(iso, c.district_level(iso), c.CACHE)
    regions = load_units_in_country(iso, 1, c.CACHE).set_index("gid")["name"]
    table = both("district_shares").set_index("gid").loc[units["gid"]]
    share = np.concatenate([[0.0], table.pop_share.to_numpy()])
    verdict = pd.read_csv(c.RESULTS / "flood_chance_rule_countries.csv").set_index("country").loc[iso]
    passed = verdict["verdict"] == "pass"

    f = int(np.ceil(max(height, width) / LONGEST))
    shape = (-(-height // f), -(-width // f))
    names = ["loss", "area", "inside"] + (["known", "wet", "chance", "filled"] if passed else [])
    total = {k: np.zeros(shape) for k in names}
    drawn = np.zeros(shape, dtype="int64")
    for unit, row, col in placed:
        grid = np.load(GRID / f"pixel_exposure_{unit.lower()}.npz")
        lead = ((row % f, 0), (col % f, 0))  # line the block up with the drawn cells of the whole country
        district = np.pad(grid["district"], lead)
        within = np.pad(np.nan_to_num(grid["loss_share_in_district"]), lead)
        rows = lat - (np.arange(district.shape[0]) + (row - row % f) + 0.5) * c.STEP
        area = np.broadcast_to(((c.STEP * 111.32) ** 2 * np.cos(np.radians(rows)))[:, None], district.shape)
        inside = district > 0
        layers = {"loss": np.where(inside, share[district] * within, 0.0), "area": np.where(inside, area, 0.0), "inside": inside}  # fmt: skip
        if passed:
            z = np.load(GRID / f"flood_probability_v2_{unit.lower()}{CHANCE_TAG.get(iso, '_auto')}.npz")
            assert z["p_median"].shape == grid["district"].shape and np.allclose(z["origin"], grid["origin"])
            p, status = np.pad(z["p_median"], lead), np.pad(z["status"], lead)
            known = np.isfinite(p) & (status > 0) & inside
            layers |= {"known": known, "wet": (np.pad(z["persistent_or_permanent"], lead) > 0) & inside, "chance": np.where(known, p, 0), "filled": (status == 2) & inside}  # fmt: skip
        for k, v in layers.items():
            small = blocks(v, f)
            at = np.s_[row // f : row // f + small.shape[0], col // f : col // f + small.shape[1]]
            total[k][at] += small
        # district number of each drawn cell: the largest number present would favour one side, so take the middle cell, else the maximum
        pad = np.pad(district, ((0, -district.shape[0] % f), (0, -district.shape[1] % f)))
        middle = pad[f // 2 :: f, f // 2 :: f]
        any_district = pad.reshape(small.shape[0], f, small.shape[1], f).max(axis=(1, 3))
        number = np.where(middle > 0, middle, any_district)
        drawn[at] = np.where((drawn[at] == 0) | (middle > 0), np.where(number > 0, number, drawn[at]), drawn[at])

    loss_block, area_block = total["loss"], total["area"]
    land = area_block > 0
    density = np.divide(loss_block, area_block, out=np.zeros_like(loss_block), where=land)
    top = float(np.log10(density.max()))
    code = np.where(land, 1, 0)
    seen = density > 10 ** (top - DECADES)
    code[seen] = 2 + np.round((np.log10(density[seen]) - top + DECADES) / DECADES * 253)
    back = np.where(code >= 2, 10 ** (top - DECADES + (code - 2) / 253 * DECADES), 0) * area_block
    print(iso, "factor", f, "cells", land.shape, "share kept", round(loss_block.sum(), 6), "after rounding", round(back.sum(), 4))  # fmt: skip

    shares = pd.read_csv(c.RESULTS / "flood_share_global.csv").set_index("ISO").loc[iso]
    meta = dict(
        iso=iso,
        width=land.shape[1],
        height=land.shape[0],
        cell_km=round(f * c.STEP * 111.32, 2),
        lat_top=round(lat, 5),
        cell_deg=f * c.STEP,
        aspect=round(land.shape[1] * float(np.cos(np.radians(lat - height * c.STEP / 2))) / land.shape[0], 4),
        top=top,
        decades=DECADES,
        p999=float(np.quantile(density[density > 0], 0.999)),
        flood_share=[round(float(shares[k]), 4) for k in ("shrunk_share_k10", "shrunk_lb89", "shrunk_ub89")],
        priced_events=[int(shares.priced_flood_events), int(shares.priced_events)],
        loss=png(code, drawn >> 8, drawn & 255),
        districts=[
            [n, regions.get(".".join(g.split(".")[:2]) + "_1", ""), float(f"{s:.4g}"), int(p)]
            for g, n, s, p in zip(units["gid"], units["name"], table.pop_share, table.pop2020, strict=True)
        ],
    )
    if shares.priced_events <= FEW_EVENTS:
        meta["share_error"] = FEW_ERROR
    if passed:
        n_known, n_in = total["known"], total["inside"]
        chance = np.divide(total["chance"], n_known, out=np.zeros(shape), where=n_known > 0)
        kind = np.where(total["wet"] > n_in / 2, 3, np.where(n_known == 0, 4, np.where(total["filled"] > n_known / 2, 2, 1)))  # fmt: skip
        kind = np.where(land, kind, 0)
        scale = np.clip(np.log(np.maximum(chance, 1e-9) / LOW_CHANCE) / np.log(CHANCE_TOP / LOW_CHANCE), 0, 1)
        level = np.where(chance < LOW_CHANCE, 0, 1 + np.round(scale * 254))
        meta["chance"] = png(level, kind, np.zeros(shape))
        meta["chance_scale"] = [LOW_CHANCE, CHANCE_TOP]
        shown = np.isin(kind, (1, 2))
        print("  chance: low", round((level[shown] == 0).mean(), 3), "standing water", round((kind == 3).sum() / land.sum(), 3), "filled", round((kind == 2).sum() / land.sum(), 3))  # fmt: skip
    else:
        names_of = json.loads((OUT / "countries.json").read_text("utf8"))
        meta["chance_note"] = NOTES[verdict["code"]].format(c=names_of.get(iso.lower(), names_of.get(iso, iso)))
    path = OUT / f"map_{iso.lower()}.json"
    path.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    print("  wrote", path, round(path.stat().st_size / 1e6, 2), "MB")
    return dict(chance="chance" in meta)


def main() -> None:
    index = OUT / "maps.json"
    have = json.loads(index.read_text()) if index.exists() else {}
    for iso in sys.argv[1:]:
        have[iso.upper()] = export(iso.upper())
    index.write_text(json.dumps(have, sort_keys=True))


if __name__ == "__main__":
    main()
