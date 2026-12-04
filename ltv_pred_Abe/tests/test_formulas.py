"""Run from ltv_pred_Abe/:  python -m pytest tests"""
import numpy as np
import pytest
from scipy.integrate import quad

from src.abe_model import AbeModel
from src.cltv_predictor import CLTVPredictor
from src.data_loader import AbeSimulator
from src.map_estimator import MAPEstimator

PARAMS = (2.0, 0.08, 0.5, 0.01)
Z, R = 0.4, 40.0


def monte_carlo(params, z, r, horizon, discount, n=200_000, seed=0):
    """Brute force: simulate from the last purchase, keep paths consistent with silence up to r."""
    a, b, k, mu = params
    rng = np.random.default_rng(seed)
    life = rng.exponential(1.0 / mu, n)
    draw = lambda size: np.maximum(0.0, rng.logistic((a - k * z) / b, 1.0 / b, size))
    t = draw(n)
    keep = ~((t <= np.minimum(life, r)))
    life, t = life[keep], t[keep]
    alive = life > r
    t = np.where(t > r, t, np.inf)
    month = alive & (t <= np.minimum(life, r + 30))
    count = np.zeros(t.size)
    active = alive & (t <= np.minimum(life, r + horizon))
    while active.any():
        count[active] += np.exp(-np.log1p(discount) * (t[active] - r) / 365)
        t[active] += draw(active.sum())
        active &= t <= np.minimum(life, r + horizon)
    return alive.mean(), month.mean(), count.mean()


def test_censored_term_matches_direct_integration():
    a, b, k, mu = PARAMS
    m = AbeModel()
    surv = lambda x: 1.0 - m.G(a, b, k, np.array(x), Z).item()
    integral = quad(lambda x: mu * np.exp(mu * (R - x)) * surv(x), 0, R)[0]
    assert m.log_censored_term(a, b, k, mu, R, Z) == pytest.approx(np.log(surv(R) + integral), rel=1e-8)


def test_forecasts_match_monte_carlo():
    c = CLTVPredictor()
    alive, month, count = monte_carlo(PARAMS, Z, R, 365, 0.15)
    assert c.probability_alive(PARAMS, Z, R) == pytest.approx(alive, abs=0.005)
    assert c.next_month_purchase_prob(PARAMS, Z, R) == pytest.approx(month, abs=0.005)
    assert c.expected_purchases_horizon(PARAMS, Z, R, 365, 0.15) == pytest.approx(count, rel=0.01)


def test_cltv_depends_on_churn_and_can_exceed_one_purchase():
    c = CLTVPredictor()
    low = c.compute_cltv((2.0, 0.08, 0.5, 0.001), Z, R)
    high = c.compute_cltv((2.0, 0.08, 0.5, 0.05), Z, R)
    assert low > 1.0 > 0.0 and low > 3 * high


def test_map_recovers_shared_parameters():
    """Pooled fit over many simulated customers (checks the likelihood itself)."""
    truth = dict(a=3.0, b=0.1, k=0.5, mu=0.005)
    sim = AbeSimulator(np.random.default_rng(1))
    users = [sim.simulate_one_user(i, truth) for i in range(400)]
    est = MAPEstimator()

    def objective(p):
        return sum(est.model.neg_log_likelihood_for_scipy(
            p, u["intervals"], u["recency"], u["T"], u["playtimes"], u["playtime_last"]) for u in users)

    from scipy.optimize import minimize
    res = minimize(objective, [1.0, 0.05, 0.0, 0.05], method="L-BFGS-B", bounds=est.bounds)
    a, b, k, mu = res.x
    assert a == pytest.approx(3.0, rel=0.1)
    assert b == pytest.approx(0.1, rel=0.1)
    assert k == pytest.approx(0.5, abs=0.2)
    assert mu == pytest.approx(0.005, rel=0.2)
