"""Does machine learning forecast the flow at Bojonegoro better than a linear regression?"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_analysis import BLUE, GREEN, LEARN_UNTIL, MUTED, ORANGE, ROOT, TARGET, TEST_FROM, UPSTREAM
from rivers import flood, learning

COLOURS = {"Persistence": MUTED, "Linear regression": BLUE, "Neural network": ORANGE, "Boosted trees": GREEN}


def main():
    flow = pd.read_parquet(ROOT / "data" / "flow.parquet").astype(float)
    limit = flood.return_level(flood.yearly_peaks(flow[TARGET]), 2)
    truth = flow[TARGET][TEST_FROM:]
    rows = []
    for days in (1, 3, 5, 7):
        forecasts = {
            "Persistence": flow[TARGET].shift(days),
            "Linear regression": flood.forecast(flow[UPSTREAM], TARGET, days, LEARN_UNTIL),
            "Neural network": learning.forecast(flow[UPSTREAM], TARGET, days, LEARN_UNTIL, learning.neural_networks()),
            "Boosted trees": learning.forecast(flow[UPSTREAM], TARGET, days, LEARN_UNTIL, learning.boosted_trees())}
        for name, forecast in forecasts.items():
            forecast = forecast.reindex(truth.index)
            top = truth >= limit
            rows.append({"days_ahead": days, "model": name, "efficiency": flood.score(truth, forecast),
                         "error_on_flood_days": np.sqrt(((forecast - truth)[top] ** 2).mean()),
                         "bias_on_flood_days": (forecast - truth)[top].mean(),
                         **flood.hits(truth, forecast, limit)})
    table = pd.DataFrame(rows)
    table.round({"efficiency": 3, "error_on_flood_days": 0, "bias_on_flood_days": 0}).to_csv(
        ROOT / "results" / "model_comparison.csv", index=False)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    for i, (name, colour) in enumerate(COLOURS.items()):
        part = table[table["model"] == name]
        left.plot(part["days_ahead"], part["efficiency"], color=colour, marker="o", linewidth=2, label=name)
        right.bar(np.arange(4) + (i - 1.5) * 0.2, part["found"], width=0.18, color=colour)
    left.set(xlabel="Days ahead", ylabel="Nash-Sutcliffe efficiency", xticks=[1, 3, 5, 7], ylim=(0, 1.03))
    left.legend(frameon=False, loc="lower left")
    right.axhline(table["floods"].iloc[0], color=MUTED, linewidth=1, linestyle="--")
    right.text(3.45, table["floods"].iloc[0] + 0.5, "all floods", ha="right", color=MUTED)
    right.set(xlabel="Days ahead", ylabel="Floods found", ylim=(0, 42))
    right.set_xticks(range(4), [1, 3, 5, 7])
    for ax in (left, right):
        ax.grid(axis="y")
    fig.savefig(ROOT / "figures" / "model_comparison.png", dpi=150)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
