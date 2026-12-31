import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rivers import flood, learning

DAYS = pd.date_range("2000-01-01", periods=1500)
UPSTREAM = pd.Series(np.random.default_rng(0).gamma(2, 50, 1500), index=DAYS).rolling(3, min_periods=1).mean()
FLOWS = pd.DataFrame({"up": UPSTREAM, "down": UPSTREAM.shift(2).bfill()})


def test_forecast_carries_the_date_it_is_for():
    result = learning.forecast(FLOWS, "down", 2, "2002-12-31", [LinearRegression()])
    assert result.index[0] == DAYS[learning.DAYS - 1] + pd.Timedelta(days=2)
    assert flood.score(FLOWS["down"]["2003":], result["2003":]) > 0.999


def test_later_days_do_not_change_the_training():
    changed = FLOWS.copy()
    changed.loc["2003-01-01":] *= 5
    one, two = (learning.forecast(f, "down", 2, "2002-12-31", [LinearRegression()]) for f in (FLOWS, changed))
    assert np.allclose(one["2001"], two["2001"])
