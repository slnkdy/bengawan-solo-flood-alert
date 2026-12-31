"""Download elevation and sea depth for the relief in the maps (Terrain Tiles on AWS)."""

import io
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{}/{}/{}.png"
AREAS = {"elevation.npz": ((110.3, 112.8, -8.3, -6.6), 9, 1400)}  # file: (west, east, south, north), zoom level, width in pixels


def tile(zoom, x, y, tries=5):
    for attempt in range(tries):
        try:
            picture = Image.open(io.BytesIO(urllib.request.urlopen(URL.format(zoom, x % 2**zoom, y), timeout=40).read()))
            red, green, blue = np.moveaxis(np.asarray(picture.convert("RGB"), float), -1, 0)
            return red * 256 + green + blue / 256 - 32768  # metres
        except OSError:
            if attempt == tries - 1:
                raise


def elevation(box, zoom, width):
    west, east, south, north = box
    size = 256 * 2**zoom
    lon = np.linspace(west, east, width)
    lat = np.linspace(north, south, round(width * (north - south) / (east - west)))
    column = (lon + 180) / 360 * size  # Web Mercator pixels
    row = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * size
    x = range(int(column[0] // 256), int(column[-1] // 256) + 1)
    y = range(int(row[0] // 256), int(row[-1] // 256) + 1)
    mosaic = np.block([[tile(zoom, i, j) for i in x] for j in y])
    place = np.meshgrid(row - 256 * y[0] - 0.5, column - 256 * x[0] - 0.5, indexing="ij")
    return lon, lat, map_coordinates(mosaic, place, order=1, mode="nearest")


if __name__ == "__main__":
    for name, (box, zoom, width) in AREAS.items():
        lon, lat, height = elevation(box, zoom, width)
        np.savez_compressed(ROOT / "data" / name, lon=lon.astype("f4"), lat=lat.astype("f4"),
                            height=height.round().astype("i2"))
