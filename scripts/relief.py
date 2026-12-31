"""Shaded relief for the location maps. data/elevation.npz comes from scripts/download_elevation.py."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

LAND = LinearSegmentedColormap.from_list("land", ["#e9e7dd", "#dcd8c6", "#cbc3a8", "#b5a98c", "#a3957a"])
SEA = LinearSegmentedColormap.from_list("sea", ["#a9c4dc", "#bfd5e7", "#d3e3f0", "#e6f0f8"])


def light(height, step, exaggeration):
    """Brightness of each cell under a sun 45 degrees high in the north-west. Flat ground gives 0."""
    down, right = np.gradient(height * exaggeration / step)  # rows run from north to south
    return (1 + (right + down) / np.sqrt(2)) / np.sqrt(2 * (1 + right**2 + down**2)) - np.sqrt(0.5)


def shade(height, lon, lat, strength=0.45, top=3000, deep=5000):
    """RGB picture of land and sea, lit from the north-west."""
    step = abs(lon[1] - lon[0]) * 111_000
    sun = light(np.where(height > 0, height, height / 4), step, 6 if step < 3000 else 20)
    color = np.where((height > 0)[..., None], LAND(np.clip(height / top, 0, 1))[..., :3],
                     SEA(1 - np.clip(-height / deep, 0, 1))[..., :3])
    weight = np.where(height > 0, strength, strength / 3)[..., None]
    return np.clip(color * (1 + 2 * weight * sun[..., None]), 0, 1)


def draw(ax, file, transform, **options):
    data = np.load(file)
    lon, lat, height = data["lon"], data["lat"], data["height"].astype(float)
    ax.imshow(shade(height, lon, lat, **options), extent=(lon[0], lon[-1], lat[-1], lat[0]), transform=transform,
              interpolation="bilinear", zorder=0)
    return lon, lat, height
