import numpy as np
import pytest

from src.abe_model import AbeModel
from src.weather_model import DailyData, WeatherModel, log_likelihood, log_no_buy, order_value
from src.weather_sim import climatology, simulate

A, B, MU = 2.0, 0.2, 0.03
THETA = np.array([A, np.log(B), np.log(MU)])
BETA = np.array([0.6, -0.3])


def buy_prob(since, x):
    return -np.expm1(float(log_no_buy(A, B, x @ BETA, since)))


def one_customer(days=25):
    rng = np.random.default_rng(0)
    y = np.zeros(days, dtype=bool)
    y[[0, 4, 9, 11]] = True
    weather = np.column_stack([rng.normal(0, 1, days), rng.random(days) < 0.3])
    return DailyData(y[None, :], weather[None], np.array([0])), y, weather


def test_constant_weather_matches_abe_survival():
    eta = 0.2
    got = np.exp(sum(float(log_no_buy(A, B, eta, s)) for s in range(1, 31)))
    model = AbeModel()
    surv = lambda t: 1.0 - float(model.G(A, B, 1.0, np.array(float(t)), eta))
    assert got == pytest.approx(surv(30) / surv(0), rel=1e-8)


def test_likelihood_matches_summing_over_the_churn_day():
    data, y, weather = one_customer()
    total = 0.0
    # the day the customer is found gone (len(y) = still here at the end)
    for gone in range(1, len(y) + 1):
        if y[gone:].any():
            continue                                  # cannot buy after leaving
        p, since = 1.0, 1
        for t in range(1, gone):
            q = buy_prob(since, weather[t])
            p *= np.exp(-MU) * (q if y[t] else 1 - q)
            since = 1 if y[t] else since + 1
        total += p * (1 - np.exp(-MU) if gone < len(y) else 1.0)
    got = log_likelihood(THETA, BETA, weather, data.since[0], data.purchases[0],
                         data.between[0], data.tail[0])
    assert float(got) == pytest.approx(np.log(total), rel=1e-8)


def test_forecast_matches_monte_carlo():
    data, _, _ = one_customer()
    future = np.random.default_rng(1).normal(0, 1, (40, 2))
    model = WeatherModel()
    model.theta, model.beta = THETA[None], BETA
    out = model.forecast(data, future[None])

    rng = np.random.default_rng(2)
    n = 200_000
    alive = np.ones(n, dtype=bool)                    # given alive at the cutoff
    since = np.full(n, int(data.recency[0]))
    count, bought30 = np.zeros(n), np.zeros(n, dtype=bool)
    for t in range(40):
        alive &= rng.random(n) < np.exp(-MU)
        keep = np.exp(np.asarray(log_no_buy(A, B, future[t] @ BETA, since + 1)))
        buy = alive & (rng.random(n) > keep)
        since = np.where(buy, 0, since + 1)
        count += buy * (t < 28)
        bought30 |= buy & (t < 30)
    p_alive = float(out["p_alive"][0])
    assert 0 < p_alive < 1
    assert float(out["purchases_28d"][0]) == pytest.approx(p_alive * count.mean(), rel=0.01)
    assert float(out["p_buy_30d"][0]) == pytest.approx(p_alive * bought30.mean(), abs=0.005)


def test_fit_recovers_the_weather_effect():
    data, future, truth, _ = simulate(1000, horizon=30, start=180)
    model = WeatherModel().fit(data)
    assert model.converged
    np.testing.assert_allclose(model.beta, truth["beta"], atol=0.07)
    np.testing.assert_allclose(model.theta.mean(0)[:2], truth["theta"].mean(0)[:2], atol=0.25)
    out = model.forecast(data, climatology(future, n_days=30, start=180))
    assert ((out["p_alive"] >= 0) & (out["p_alive"] <= 1)).all()


def test_order_value_shrinks_small_samples_more():
    rng = np.random.default_rng(0)
    many = lambda level, n: list(level * np.exp(rng.normal(0, 0.2, n)))
    history = [many(level, 20) for level in (100, 130, 160, 200, 240)]
    one, twenty = order_value(history + [[300.0], [300.0] * 20])[-2:]
    assert one < twenty
