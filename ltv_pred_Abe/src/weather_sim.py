"""Dummy weather (roughly Japanese seasons, not observed data) and purchases."""
import numpy as np

from .weather_model import DailyData

FEATURES = ["temperature", "rain"]
TRUE_BETA = np.array([0.6, -0.3])           # per 10 degrees, rainy day


def weather(n_days: int, n_regions: int = 3, seed: int = 0, start: int = 0):
    """
    (n_regions, n_days, 2): (daily max temperature - 20) / 10 and a rain flag.
    start is the day of the year of the first row (0 = 1 January).
    """
    rng = np.random.default_rng(seed)
    day = np.arange(start, start + n_days)
    normal = 20.0 - 11.0 * np.cos(2 * np.pi * (day - 25) / 365.0)
    shared = np.zeros(n_days)
    for t in range(1, n_days):
        shared[t] = 0.7 * shared[t - 1] + rng.normal(0, 2.0)
    out = np.zeros((n_regions, n_days, 2))
    for r in range(n_regions):
        temp = normal + 2.0 * (r - (n_regions - 1) / 2) + shared + rng.normal(0, 1.0, n_days)
        out[r, :, 0] = (temp - 20.0) / 10.0
        out[r, :, 1] = rng.random(n_days) < 0.3
    return out


def simulate(n: int = 10_000, days: int = 365, horizon: int = 365, beta=TRUE_BETA,
             seed: int = 1, start: int = 0):
    """
    Everyone buys on day 0. Returns (data for the first `days`, future weather,
    truth, future purchases of shape (n, horizon)).
    """
    rng = np.random.default_rng(seed)
    sky = weather(days + horizon, seed=seed, start=start)
    region = rng.integers(0, sky.shape[0], n)
    interval = np.exp(rng.normal(np.log(10.0), 0.5, n))
    a = rng.normal(2.5, 0.4, n)
    b = a / interval
    mu = np.exp(rng.normal(np.log(0.002), 0.5, n))
    alive, since = np.ones(n, dtype=bool), np.zeros(n)
    y = np.zeros((n, days + horizon), dtype=bool)
    y[:, 0] = True
    for t in range(1, days + horizon):
        alive &= rng.random(n) < np.exp(-mu)
        s = since + 1
        eta = sky[region, t] @ np.asarray(beta)
        keep = np.exp(np.logaddexp(0, -a + b * (s - 1) + eta) - np.logaddexp(0, -a + b * s + eta))
        y[:, t] = alive & (rng.random(n) > keep)
        since = np.where(y[:, t], 0, s)
    truth = {"theta": np.column_stack([a, np.log(b), np.log(mu)]), "beta": np.asarray(beta, float)}
    return DailyData(y[:, :days], sky[:, :days], region), sky[:, days:], truth, y[:, days:]


def climatology(future_weather, known_days: int = 14, n_days: int = 365, start: int = 0):
    """
    What is known in advance: the first `known_days` (stands in for a forecast,
    assumed perfect here), then the seasonal normal. `start` is the day of the
    year of the first future day.
    """
    day = np.arange(start, start + n_days)
    regions = future_weather.shape[0]
    out = np.zeros((regions, n_days, 2))
    for r in range(regions):
        normal = 20.0 - 11.0 * np.cos(2 * np.pi * (day - 25) / 365.0) + 2.0 * (r - (regions - 1) / 2)
        out[r, :, 0] = (normal - 20.0) / 10.0
        out[r, :, 1] = 0.3
    out[:, :known_days] = future_weather[:, :known_days]
    return out
