import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rivers import flood

DAYS = pd.date_range("2000-01-01", periods=3000, freq="D")


def rainy_river():
    rain = np.random.default_rng(2).gamma(0.3, 60, len(DAYS))
    return pd.Series(np.convolve(rain, 0.7 ** np.arange(20))[:len(DAYS)], index=DAYS)


def test_gumbel_levels_match_a_known_distribution():
    peaks = np.random.default_rng(1).gumbel(2000, 500, 200_000)
    exact = 2000 - 500 * np.log(-np.log(1 - 1 / 100))
    assert np.isclose(flood.return_level(peaks, 100), exact, rtol=0.01)


def test_rain_year_puts_december_and_january_together():
    flow = pd.Series(1.0, index=pd.date_range("2000-09-01", "2002-08-31", freq="D"))
    flow["2000-12-31"], flow["2001-01-01"] = 50, 40
    assert flood.yearly_peaks(flow).to_dict() == {2001: 50, 2002: 1}


def test_high_days_close_together_are_one_flood():
    flow = pd.Series(1.0, index=DAYS)
    flow.iloc[[10, 11, 15, 60]] = [5, 9, 6, 7]
    found = flood.floods(flow, 5)
    assert len(found) == 2 and found["peak_m3s"].tolist() == [9, 7]


def test_lead_time_and_forecast_find_a_delay_of_three_days():
    upstream = rainy_river()
    flows = pd.DataFrame({"up": upstream, "down": 2 * upstream.shift(3).bfill() + 10})
    assert flood.lead_time(flows["up"], flows["down"]) == 3
    guess = flood.forecast(flows, "down", 3, "2004-12-31")
    assert flood.score(flows["down"]["2005":], guess["2005":]) > 0.999


def test_forecast_does_not_use_the_future():
    flows = pd.DataFrame({"up": rainy_river()})
    changed = flows.copy()
    changed.loc["2007-01-01":, "up"] = 0
    first, second = (flood.forecast(f, "up", 2, "2004-12-31") for f in (flows, changed))
    assert np.allclose(first[:"2007-01-02"], second[:"2007-01-02"])


def test_hits_counts_missed_floods_and_false_alarms():
    real, guess = pd.Series(1.0, index=DAYS), pd.Series(1.0, index=DAYS)
    real.iloc[[100, 300]], guess.iloc[[101, 500]] = 9, 9
    assert flood.hits(real, guess, 5) == {"floods": 2, "found": 1, "missed": 1, "false_alarms": 1}


def test_alert_classes_rise_with_the_flow():
    peaks = np.random.default_rng(3).gumbel(2000, 500, 80)
    level = flood.return_level(peaks, [2, 5, 10])
    assert flood.alert(np.array([0, *(level + 1)]), peaks).tolist() == [0, 1, 2, 3]
