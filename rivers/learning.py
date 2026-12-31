"""Machine learning alternatives to the linear forecast. They see the same reaches and the same training years."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DAYS = 6


def inputs(flows):
    """Flow of the last six days at every reach, and the time of year."""
    table = pd.DataFrame({f"{name}_{k}": flows[name].shift(k) for name in flows for k in range(DAYS)})
    season = 2 * np.pi * flows.index.dayofyear / 365.25
    return table.assign(sine=np.sin(season), cosine=np.cos(season)).dropna()


def neural_networks(members=4):
    return [make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(48, 24), alpha=1.0, learning_rate_init=2e-3,
                                                         early_stopping=True, max_iter=80, random_state=seed))
            for seed in range(members)]


def boosted_trees():
    return [HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=5, random_state=0)]


def forecast(flows, target, days, last_training_day, models):
    """Mean forecast of `models` for the target, dated on the day that is forecast. They learn the change in flow."""
    x = inputs(flows)
    change = (flows[target].shift(-days) - flows[target]).reindex(x.index)
    training = x.index <= pd.Timestamp(last_training_day) - pd.Timedelta(days=days)
    size = change[training].std()
    changes = [model.fit(x[training], change[training] / size).predict(x) * size for model in models]
    result = flows[target].reindex(x.index) + np.mean(changes, axis=0)
    result.index = result.index + pd.Timedelta(days=days)
    return result.clip(lower=0)
