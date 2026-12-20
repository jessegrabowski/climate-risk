"""Parse DesInventar XML exports into a flat table (events only).

Usage: pixi run python experiments/joint_flood/di_parse.py <iso3_lower>...
Writes results/2026-12-13-joint-flood/di_<iso>.csv. Data stay under data/ (licence: see summary).
"""

import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "2026-12-13-joint-flood"
KEEP = ["serial", "level0", "level1", "level2", "name0", "name1", "name2", "evento", "lugar", "fechano", "fechames",
        "fechadia", "muertos", "heridos", "desaparece", "afectados", "vivdest", "vivafec", "valorloc", "valorus",
        "hay_muertos", "hay_afectados", "hay_vivdest", "descausa", "nhectareas", "damnificados", "evacuados",
        "duracion", "glide", "approved"]


def parse(iso: str) -> int:
    path = ROOT / "data" / "desinventar" / iso / f"DI_export_{iso}.xml"
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT / f"di_{iso}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(KEEP)
        in_f = False
        for ev, el in ET.iterparse(path, events=("start", "end")):
            if ev == "start" and el.tag == "fichas":
                in_f = True
            elif ev == "end" and el.tag == "fichas":
                break
            elif ev == "end" and in_f and el.tag == "TR":
                w.writerow([(el.findtext(k) or "").strip() for k in KEEP])
                n += 1
                el.clear()
    return n


if __name__ == "__main__":
    for iso in sys.argv[1:]:
        print(iso, parse(iso))
