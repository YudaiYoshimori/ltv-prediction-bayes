import numpy as np

from src.abe_model import AbeModel
from src.data_loader import AbeSimulator
from src.hierarchical import CustomerData, HierarchicalEstimator, purchase_log_likelihood

TRUTH = {"a": 3.0, "b": 0.1, "k": 0.5, "mu": 0.003}


def customers(n):
    return AbeSimulator(np.random.default_rng(0)).simulate_population(
        n, true_param_generator=lambda i: TRUTH)


def test_jax_likelihood_matches_numpy():
    df = customers(20)
    params = [np.full(20, TRUTH[p]) for p in ("a", "b", "k", "mu")]
    got = np.asarray(purchase_log_likelihood(*params, CustomerData.from_frame(df)))
    model = AbeModel()
    expected = [model.log_likelihood(*TRUTH.values(), u.intervals, u.recency, u["T"],
                                     u.playtimes, u.playtime_last) for _, u in df.iterrows()]
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_fit_and_predict_smoke():
    est = HierarchicalEstimator(num_warmup=100, num_samples=100, num_chains=1).fit(customers(30))
    out = est.predict(n_draws=5)
    assert len(out) == 30
    assert out["next_month_purchase_prob"].between(0, 1).all()
    assert (out["cltv"] >= 0).all() and (out["cltv_q05"] <= out["cltv_q95"]).all()
