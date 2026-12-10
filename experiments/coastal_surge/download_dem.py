"""
Download Copernicus DEM GLO-90 tiles (1 degree, 3 arc-second, EGM2008 heights) listed in tiles.txt.

Open AWS bucket ``copernicus-dem-90m``, no account. Tiles with no land are not in the bucket and are skipped.
Usage: ``pixi run python experiments/coastal_surge/download_dem.py [LIMIT]``  ->  data/raw/coastal_surge/cop90/
Resumable: finished tiles are skipped. Four downloads at a time.
"""

import subprocess
import sys

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("data/raw/coastal_surge/cop90")
URL = "https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{n}_00_{e}_00_DEM/Copernicus_DSM_COG_30_{n}_00_{e}_00_DEM.tif"


def name(lat: int, lon: int) -> tuple[str, str]:
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}", f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"


def fetch(tile: tuple[int, int]) -> str:
    n, e = name(*tile)
    target = ROOT / f"{n}{e}.tif"
    if target.exists():
        return "have"
    part = target.with_name(target.name + ".part")
    done = subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(part), URL.format(n=n, e=e)], capture_output=True)
    if done.returncode:
        part.unlink(missing_ok=True)
        return "none" if b"404" in done.stderr or done.returncode == 22 else "error"
    part.rename(target)
    return "ok"


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    tiles = [
        tuple(map(int, line.split())) for line in Path("experiments/coastal_surge/tiles.txt").read_text().splitlines()
    ]
    if len(sys.argv) > 1:
        tiles = tiles[:: max(1, len(tiles) // int(sys.argv[1]))][: int(sys.argv[1])]
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(4) as pool:
        for number, result in enumerate(pool.map(fetch, tiles), 1):
            counts[result] = counts.get(result, 0) + 1
            if number % 200 == 0 or number == len(tiles):
                print(number, len(tiles), counts, flush=True)


if __name__ == "__main__":
    main()
