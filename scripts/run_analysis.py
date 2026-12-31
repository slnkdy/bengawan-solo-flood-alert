"""Flood levels, forecasts and a check against reported floods for the Bengawan Solo."""

import json
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patheffects import withStroke
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import relief
from rivers import flood

INK, MUTED, GRID, BLUE, ORANGE, GREEN = "#191919", "#666666", "#e4e3dd", "#257de0", "#f47230", "#1a9c70"
ALERT = {"watch": "#f2c230", "warning": "#ee7a22", "danger": "#c4281c"}
PLACES = {"surakarta": ("Surakarta", 110.883, -7.521), "madiun": ("Madiun", 111.511, -7.631),
          "ngawi": ("Ngawi", 111.462, -7.362), "cepu": ("Cepu", 111.628, -7.154),
          "bojonegoro": ("Bojonegoro", 111.879, -7.144), "babat": ("Babat", 112.148, -7.108)}
TARGET, LEARN_UNTIL, TEST_FROM = "bojonegoro", "1999-12-31", "2000-01-01"
UPSTREAM = ["surakarta", "sragen", "madiun", "ngawi", "cepu", "bojonegoro"]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "grid.color": GRID, "axes.axisbelow": True})


def map_figure(lead):
    fig, ax = plt.subplots(figsize=(11, 6.6), layout="constrained", subplot_kw={"projection": ccrs.PlateCarree()})
    relief.draw(ax, ROOT / "data" / "elevation.npz", ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), edgecolor=MUTED, linewidth=0.6)
    halo = [withStroke(linewidth=3, foreground="white")]
    for part in json.loads((ROOT / "data" / "basin.geojson").read_text())["features"]:
        inside, order = part["properties"]["basin"], part["properties"]["order"]
        line = shape(part["geometry"])
        if order == 0:  # the outline of the basin
            ax.add_geometries([line], ccrs.PlateCarree(), facecolor="#257de01a", edgecolor=INK, linewidth=1.4, zorder=2)
        else:
            ax.add_geometries([line], ccrs.PlateCarree(), facecolor="none", edgecolor=BLUE if inside else "#8fa9c4",
                              linewidth=0.25 * 1.5**order if inside else 0.9, zorder=2.5)
    for name, lon, lat, angle in (("Bengawan Solo", 111.17, -7.29, 4), ("Kali Madiun", 111.40, -7.52, 78)):
        ax.text(lon, lat, name, color="#0f4c94", style="italic", rotation=angle, ha="center", va="center",
                path_effects=halo, zorder=4)
    ax.set_extent([110.4, 112.72, -8.2, -6.72])
    ax.spines["geo"].set_edgecolor(GRID)
    shift = {"surakarta": (-10, -4, "right"), "madiun": (12, -4, "left"), "ngawi": (10, -16, "left"),
             "cepu": (-6, 12, "center"), "bojonegoro": (0, -28, "center"), "babat": (4, 12, "left")}
    for name, (label, lon, lat) in PLACES.items():
        ax.plot(lon, lat, "o", color=ORANGE if name == TARGET else INK, markersize=10, markeredgecolor="white", zorder=5)
        days = "" if name in (TARGET, "babat") else f"\n{lead[name]} day{'s' * (lead[name] > 1)} ahead"
        x, y, align = shift[name]
        ax.annotate(label + days, (lon, lat), (x, y), textcoords="offset points", ha=align,
                    path_effects=halo, zorder=5)
    ax.set_title("The Bengawan Solo basin, its rivers and the lead time to Bojonegoro", loc="left", fontweight="bold")
    fig.savefig(ROOT / "figures" / "map.png", dpi=150)
    plt.close(fig)


def draw_levels(ax, peaks, text=True):
    for (name, years), color in zip(flood.LEVELS.items(), ALERT.values()):
        level = flood.return_level(peaks, years)
        ax.axhline(level, color=color, linewidth=1.3)
        if text:
            ax.annotate(f"{name} ({years} years)", (1, level), (4, 0), xycoords=("axes fraction", "data"),
                        textcoords="offset points", va="center", fontsize=9)


def peaks_figure(peaks, reported):
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    color = np.array(["#c3d9f3", *ALERT.values()])[flood.alert(peaks, peaks)]
    ax.bar(peaks.index, peaks, color=color, width=0.75)
    draw_levels(ax, peaks)
    ax.annotate("2008: largest flood\nin the reports", (2008, peaks[2008]), (2001.5, 4300), fontsize=9, ha="center",
                arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.8})
    ax.margins(x=0.01)
    ax.grid(axis="y")
    ax.set_ylabel("Discharge (m³/s)")
    ax.set_title("Annual maximum daily discharge at Bojonegoro, in the model", loc="left", fontweight="bold")
    fig.savefig(ROOT / "figures" / "yearly_peaks.png", dpi=150)
    plt.close(fig)


def wave_figure(flows, guesses, peaks, first="2026-01-14", last="2026-01-30"):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained", sharey=True)
    for name, color in (("surakarta", MUTED), ("ngawi", GREEN), ("bojonegoro", BLUE)):
        part = flows.loc[first:last, name]
        left.plot(part.index, part, color=color, linewidth=2)
        left.annotate(PLACES[name][0], (part.idxmax(), part.max()), (0, 6), textcoords="offset points", ha="center",
                      path_effects=[withStroke(linewidth=3, foreground="white")])
    left.set_title("Flood wave of January 2026", loc="left", fontweight="bold")
    left.set_ylabel("Discharge (m³/s)")
    right.plot(flows.loc[first:last, TARGET], color=BLUE, linewidth=2, label="Model")
    for days, style in ((1, "-"), (3, "--")):
        right.plot(guesses[days][first:last], color=ORANGE, linewidth=1.6, linestyle=style,
                   label=f"Forecast {days} day{'s' * (days > 1)} ahead")
    draw_levels(right, peaks)
    right.legend(frameon=False, loc="upper left")
    right.set_title("Bojonegoro: model and forecasts", loc="left", fontweight="bold")
    for ax in (left, right):
        ax.grid(axis="y")
        ax.set_ylim(0, 4300)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    fig.savefig(ROOT / "figures" / "flood_january_2026.png", dpi=150)
    plt.close(fig)


def skill_figure(table):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    left.plot(table.index, table["score"], "o-", color=BLUE, linewidth=2, label="Regression on upstream reaches")
    left.plot(table.index, table["score_no_change"], "o-", color=MUTED, linewidth=2, label="Persistence")
    left.set_ylim(0.5, 1.02)
    left.set_title("Nash-Sutcliffe efficiency (1 is perfect)", loc="left", fontweight="bold")
    left.legend(frameon=False, loc="lower left")
    right.bar(table.index - 0.2, table["found"], 0.36, color=BLUE, label=f"Detected, of {table['floods'].iloc[0]} floods")
    right.bar(table.index + 0.2, table["false_alarms"], 0.36, color=ORANGE, label="False alarms")
    for shift, name in ((-0.2, "found"), (0.2, "false_alarms")):
        for day, value in table[name].items():
            right.text(day + shift, value + 0.6, value, ha="center", fontsize=9)
    right.set_ylim(0, 46)
    right.legend(frameon=False, ncols=2, loc="upper left")
    right.set_title("Events at or above the watch level, 2000 to 2026", loc="left", fontweight="bold")
    for ax in (left, right):
        ax.set_xticks(table.index)
        ax.set_xlabel("Lead time (days)")
        ax.grid(axis="y")
    fig.savefig(ROOT / "figures" / "forecast_quality.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    flows = pd.read_parquet(ROOT / "data" / "flow.parquet").astype(float)
    river = flows[TARGET]
    peaks = flood.yearly_peaks(river)
    levels = pd.Series(flood.return_level(peaks, [2, 5, 10, 25, 50, 100]), index=[2, 5, 10, 25, 50, 100]).round(-1)
    levels.to_csv(ROOT / "results" / "flood_levels.csv", index_label="years", header=["m3s"])
    print(levels.to_string())
    lead = {name: flood.lead_time(flows[name], river) for name in flows}

    guesses, rows, recent = {}, {}, river[TEST_FROM:]
    for days in (1, 2, 3, 4):
        guesses[days] = flood.forecast(flows[UPSTREAM], TARGET, days, LEARN_UNTIL)
        guess = guesses[days][TEST_FROM:]
        rows[days] = {"score": flood.score(recent, guess),
                      "score_no_change": flood.score(recent, river.shift(days)[TEST_FROM:]),
                      **flood.hits(recent, guess, flood.return_level(peaks, flood.LEVELS["watch"]))}
    table = pd.DataFrame(rows).T.round(3).astype({name: int for name in ("floods", "found", "missed", "false_alarms")})
    table.to_csv(ROOT / "results" / "forecast_quality.csv", index_label="days_ahead")
    print(table.to_string())

    reported = pd.read_csv(ROOT / "data" / "reported_floods.csv", parse_dates=["first_day", "last_day"])
    margin, names = pd.Timedelta(days=2), ["normal", *flood.LEVELS]
    windows = [river[row.first_day - margin:row.last_day + margin] for row in reported.itertuples()]
    reported["model_m3s"] = [int(round(part.max(), -1)) for part in windows]
    reported["model_alert"] = [names[flood.alert(part.max(), peaks)] for part in windows]
    reported.drop(columns="source").to_csv(ROOT / "results" / "reported_floods_check.csv", index=False)
    print(reported.drop(columns="source").to_string())
    map_figure(lead)
    peaks_figure(peaks, reported)
    wave_figure(flows, guesses, peaks)
    skill_figure(table)
