"""List the 1-degree Copernicus GLO-90 tiles that touch land within BUFFER degrees of the coast (Antarctica excluded)."""

import sys

import geopandas as gpd

from shapely.geometry import box

BUFFER = 0.5  # about 50 km, the distance cap for assigning surge points
g = gpd.read_file("data/shapefiles/GSHHS_shp/i/GSHHS_i_L1.shp")
g = g[g.geometry.bounds.miny > -60]
buf = gpd.GeoSeries(g.geometry.boundary.buffer(BUFFER).values)
sidx = buf.sindex
tiles = []
for lat in range(-60, 84):
    for lon in range(-180, 180):
        b = box(lon, lat, lon + 1, lat + 1)
        hits = sidx.query(b, predicate="intersects")
        if len(hits):
            tiles.append((lat, lon))
print(len(tiles), file=sys.stderr)
with open("experiments/coastal_surge/tiles.txt", "w") as f:
    for lat, lon in tiles:
        f.write(f"{lat} {lon}\n")
