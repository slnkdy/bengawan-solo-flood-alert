"""Flood levels from yearly peaks, alert classes, separate floods, and a forecast from upstream."""

import numpy as np
import pandas as pd

LEVELS = {"watch": 2, "warning": 5, "danger": 10}  # reached on average once in so many years


def yearly_peaks(flow, first_month=9):
    """Highest day of each rain year. A year is named after the calendar year in which it ends."""
    year = flow.index.year + (flow.index.month >= first_month)
    count = flow.groupby(year).size()
    return flow.groupby(year).max()[count > 300]


def gumbel(peaks):
    """Location and scale of a Gumbel distribution, from the mean and the standard deviation."""
    scale = np.sqrt(6) / np.pi * np.std(peaks, ddof=1)
    return np.mean(peaks) - np.euler_gamma * scale, scale


def return_level(peaks, years):
    """Flow that is passed on average once in this number of years."""
    location, scale = gumbel(peaks)
    return location - scale * np.log(-np.log(1 - 1 / np.asarray(years, float)))


def alert(flow, peaks):
    """0 is normal, 1 watch, 2 warning, 3 danger."""
    return np.digitize(flow, return_level(peaks, list(LEVELS.values())))


def floods(flow, limit, gap=10):
    """Separate floods: days above the limit that are less than `gap` days apart belong together."""
    high = flow[flow >= limit]
    number = (high.index.to_series().diff() > pd.Timedelta(days=gap)).cumsum()
    return pd.DataFrame([{"start": part.index[0], "peak_day": part.idxmax(), "end": part.index[-1],
                          "peak_m3s": part.max()} for _, part in high.groupby(number)])


def lead_time(upstream, downstream, longest=8):
    """Days after which changes upstream are best seen downstream."""
    change, later = upstream.diff(), downstream.diff()
    return max(range(longest + 1), key=lambda days: change.corr(later.shift(-days)))


def features(flows, days=3):
    """Today, the days before, and a constant, for every place."""
    columns = {f"{name}_{k}": flows[name].shift(k) for name in flows for k in range(days)}
    table = pd.DataFrame(columns)
    table["one"] = 1.0
    return table


def forecast(flows, target, ahead, learn_until):
    """Flow at the target `ahead` days later, from a linear rule learnt up to a date."""
    table = features(flows)
    known = table.join(flows[target].shift(-ahead).rename("later")).dropna()[:learn_until]
    rule = np.linalg.lstsq(known.drop(columns="later"), known["later"], rcond=None)[0]
    result = (table @ rule).dropna().clip(lower=0)
    result.index += pd.Timedelta(days=ahead)
    return result.rename(target)


def score(measured, guess):
    """Nash-Sutcliffe efficiency: 1 is perfect, 0 is no better than the mean."""
    both = pd.concat([measured, guess], axis=1, keys=["a", "b"]).dropna()
    return 1 - ((both["a"] - both["b"]) ** 2).sum() / ((both["a"] - both["a"].mean()) ** 2).sum()


def hits(measured, guess, limit, slack=1):
    """Floods seen in both series, floods missed, and false alarms, with one day of slack."""
    real, seen = floods(measured, limit), floods(guess, limit)
    near = lambda one, other: any(  # noqa: E731
        (other["start"] <= one["end"] + pd.Timedelta(days=slack))
        & (other["end"] >= one["start"] - pd.Timedelta(days=slack))) if len(other) else False
    found = sum(near(flood, seen) for _, flood in real.iterrows())
    false = sum(not near(flood, real) for _, flood in seen.iterrows())
    return {"floods": len(real), "found": found, "missed": len(real) - found, "false_alarms": false}
