"""Get the river lines and the basin outline from the GEOGLOWS hydrography. Downloads about 600 MB to a temporary folder."""

import sys
import tempfile
import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
FILES = "https://geoglows-v2.s3.us-west-2.amazonaws.com/hydrography/vpu=501/"
BOX = (12267000, -939000, 12580000, -725000)  # around the basin, in Web Mercator metres
MOUTH = 510175797  # number of the last river reach before the sea


def main(folder):
    streams = gpd.read_file(f"{folder}/streams_501.gpkg", bbox=BOX).to_crs(4326)
    inside = streams["TerminalLink"] == MOUTH
    lines = streams[inside | (streams["strmOrder"] >= 4)].rename(columns={"strmOrder": "order"})
    lines = lines.assign(basin=lines["TerminalLink"] == MOUTH).dissolve(["basin", "order"]).reset_index()
    lines["geometry"] = lines.simplify(0.001)

    pieces = gpd.read_parquet(f"{folder}/catchments_501.parquet")
    basin = pieces[pieces["linkno"].isin(streams.loc[inside, "LINKNO"])].union_all()
    outline = Polygon(max(getattr(basin, "geoms", [basin]), key=lambda part: part.area).exterior).simplify(0.002)
    area = gpd.GeoSeries([outline], crs=4326).to_crs("ESRI:54034").area[0] / 1e6
    print(f"Basin area: {area:.0f} km2")

    outline = gpd.GeoDataFrame({"basin": [True], "order": [0]}, geometry=[outline], crs=4326)  # order 0 is the outline
    table = pd.concat([outline, lines[["basin", "order", "geometry"]]])
    table.to_file(ROOT / "data" / "basin.geojson", COORDINATE_PRECISION=4)


if __name__ == "__main__":
    if len(sys.argv) > 1:  # a folder that already holds the two files
        main(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as folder:
            for name in ("streams_501.gpkg", "catchments_501.parquet"):
                urllib.request.urlretrieve(FILES + name, f"{folder}/{name}")
            main(folder)
