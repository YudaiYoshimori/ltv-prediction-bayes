"""
Hierarchical Bayes estimation of the Abe model (NumPyro / NUTS).

Customer parameters are drawn from a population distribution that is estimated
from all customers at once:

    a_i      ~ Normal(m_a,  s_a)
    log b_i  ~ Normal(m_lb, s_lb)
    k_i      ~ Normal(m_k,  s_k)
    log mu_i ~ Normal(m_lm, s_lm)
    log m_i  ~ Normal(m_m,  s_m)            mean of customer i's log order value
    log x_ij ~ Normal(log m_i, omega)       order value

The purchase likelihood is the same as AbeModel.log_likelihood.
"""
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import logsumexp
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, init_to_median

from .cltv_predictor import CLTVPredictor

# the likelihood needs double precision
numpyro.enable_x64()

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)


@dataclass
class CustomerData:
    """Customers packed into padded arrays (n_customers x max_length)."""
    user_id: np.ndarray
    intervals: np.ndarray
    playtimes: np.ndarray
    mask: np.ndarray
    recency: np.ndarray
    playtime_last: np.ndarray
    log_x: np.ndarray
    x_mask: np.ndarray

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "CustomerData":
        """df columns: user_id, intervals, playtimes, recency, playtime_last, expenditures"""
        def pad(column):
            width = max(1, max(len(v) for v in column))
            values = np.zeros((len(column), width))
            mask = np.zeros((len(column), width), dtype=bool)
            for i, v in enumerate(column):
                values[i, :len(v)] = v
                mask[i, :len(v)] = True
            return values, mask

        intervals, mask = pad(list(df["intervals"]))
        playtimes, play_mask = pad(list(df["playtimes"]))
        if not np.array_equal(mask, play_mask):
            raise ValueError("intervals and playtimes must have same length")
        x, x_mask = pad(list(df["expenditures"]))
        if np.any(x[x_mask] <= 0):
            raise ValueError("expenditures must be positive")
        return cls(df["user_id"].to_numpy(), intervals, playtimes, mask,
                   df["recency"].to_numpy(float), df["playtime_last"].to_numpy(float),
                   np.log(np.where(x_mask, x, 1.0)), x_mask)


def purchase_log_likelihood(a, b, k, mu, data: CustomerData):
    """Vector of log-likelihoods, one per customer. mu * T uses T = sum(intervals) + recency."""
    f = -a[:, None] + b[:, None] * data.intervals + k[:, None] * data.playtimes
    log_g = jnp.log(b)[:, None] - jax.nn.softplus(-f) - jax.nn.softplus(f)
    llh_intervals = jnp.sum(jnp.where(data.mask, log_g, 0.0), axis=1)
    T = np.sum(data.intervals * data.mask, axis=1) + data.recency

    def log_surv(x):
        return -jax.nn.softplus(-a[:, None] + b[:, None] * x + k[:, None] * data.playtime_last[:, None])

    r = data.recency[:, None]
    upper = jnp.maximum(jnp.minimum(r, 40.0 / mu[:, None]), 1e-9)
    x = 0.5 * upper * (_NODES + 1.0)
    log_terms = (jnp.log(0.5 * upper * _WEIGHTS) + jnp.log(mu)[:, None]
                 + mu[:, None] * (r - x) + log_surv(x))
    log_censored = jnp.logaddexp(log_surv(r)[:, 0], logsumexp(log_terms, axis=1))
    return llh_intervals - mu * T + log_censored


def _model(data: CustomerData):
    n = len(data.user_id)

    def population(name, loc, scale, spread):
        m = numpyro.sample(f"m_{name}", dist.Normal(loc, scale))
        s = numpyro.sample(f"s_{name}", dist.HalfNormal(spread))
        with numpyro.plate(f"plate_{name}", n):
            z = numpyro.sample(f"z_{name}", dist.Normal(0.0, 1.0))  # non-centred
        return m + s * z

    a = numpyro.deterministic("a", population("a", 2.0, 3.0, 1.0))
    b = numpyro.deterministic("b", jnp.exp(population("log_b", np.log(0.05), 1.5, 0.5)))
    k = numpyro.deterministic("k", population("k", 0.0, 1.0, 0.5))
    mu = numpyro.deterministic("mu", jnp.exp(population("log_mu", np.log(0.01), 2.0, 1.0)))
    numpyro.factor("purchases", jnp.sum(purchase_log_likelihood(a, b, k, mu, data)))

    log_m = numpyro.deterministic("log_m", population("log_m", 4.0, 3.0, 1.0))
    omega = numpyro.sample("omega", dist.HalfNormal(1.0))
    numpyro.sample("log_x", dist.Normal(log_m[:, None], omega).mask(data.x_mask), obs=data.log_x)


class HierarchicalEstimator:
    def __init__(self, num_warmup: int = 1000, num_samples: int = 1000, num_chains: int = 2, seed: int = 0):
        self.num_warmup, self.num_samples, self.num_chains, self.seed = num_warmup, num_samples, num_chains, seed
        self.samples: Dict[str, np.ndarray] = {}

    def fit(self, df: pd.DataFrame) -> "HierarchicalEstimator":
        self.data = CustomerData.from_frame(df)
        mcmc = MCMC(NUTS(_model, target_accept_prob=0.95, init_strategy=init_to_median),
                    num_warmup=self.num_warmup, num_samples=self.num_samples,
                    num_chains=self.num_chains, chain_method="sequential", progress_bar=False)
        mcmc.run(jax.random.PRNGKey(self.seed), self.data)
        grouped = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
        self.samples = {k: v.reshape((-1,) + v.shape[2:]) for k, v in grouped.items()}
        stats = summary(grouped, group_by_chain=True)
        watched = [k for k in stats if not k.startswith("z_")]
        self.diagnostics = {
            "max_r_hat": float(max(np.nanmax(stats[k]["r_hat"]) for k in watched)),
            "min_n_eff": float(min(np.nanmin(stats[k]["n_eff"]) for k in watched)),
            "divergence_rate": float(np.mean(np.asarray(mcmc.get_extra_fields()["diverging"]))),
        }
        return self

    def predict_draws(self, n_draws: int = 200, horizon_days: float = 365.0,
                      discount_rate: float = 0.15, step_days: float = 1.0) -> Dict[str, np.ndarray]:
        """Posterior draws (n_draws x n_customers) of next-month probability and CLTV."""
        predictor = CLTVPredictor(trapz_n=64, step_days=step_days)
        total = len(self.samples["a"])
        picks = np.linspace(0, total - 1, min(n_draws, total)).astype(int)
        prob = np.zeros((len(picks), len(self.data.user_id)))
        cltv = np.zeros_like(prob)
        for row, d in enumerate(picks):
            order_value = np.exp(self.samples["log_m"][d] + 0.5 * self.samples["omega"][d] ** 2)
            for i in range(len(self.data.user_id)):
                params = [self.samples[p][d, i] for p in ("a", "b", "k", "mu")]
                z, r = self.data.playtime_last[i], self.data.recency[i]
                prob[row, i] = predictor.next_month_purchase_prob(params, z, r)
                cltv[row, i] = order_value[i] * predictor.expected_purchases_horizon(
                    params, z, r, horizon_days=horizon_days, discount_rate=discount_rate)
        return {"next_month_purchase_prob": prob, "cltv": cltv}

    def predict(self, **kwargs) -> pd.DataFrame:
        """Posterior mean and 90% interval per customer."""
        draws = self.predict_draws(**kwargs)
        out = {"user_id": self.data.user_id}
        for name, v in draws.items():
            out[name] = v.mean(axis=0)
            out[f"{name}_q05"], out[f"{name}_q95"] = np.quantile(v, [0.05, 0.95], axis=0)
        return pd.DataFrame(out)

    def score(self, df: pd.DataFrame, steps: int = 3000, learning_rate: float = 0.02) -> Dict[str, np.ndarray]:
        """
        Fast estimates for many customers: keep the population distribution from
        `fit` fixed and take each customer's posterior mode (empirical Bayes).
        Returns {"a", "b", "k", "mu"}, each of shape (1, n_customers).
        """
        data = CustomerData.from_frame(df)
        names = ("a", "log_b", "k", "log_mu")
        loc = jnp.array([self.samples[f"m_{p}"].mean() for p in names])
        scale = jnp.array([self.samples[f"s_{p}"].mean() for p in names])

        def unpack(z):
            theta = loc + scale * z
            return theta[:, 0], jnp.exp(theta[:, 1]), theta[:, 2], jnp.exp(theta[:, 3])

        def loss(z):  # separable across customers
            return -jnp.sum(purchase_log_likelihood(*unpack(z), data)) + 0.5 * jnp.sum(z ** 2)

        grad = jax.grad(loss)

        def adam(carry, t):
            z, m, v = carry
            g = grad(z)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g ** 2
            z = z - learning_rate * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            return (z, m, v), None

        zero = jnp.zeros((len(df), 4))
        (z, _, _), _ = jax.lax.scan(adam, (zero, zero, zero), jnp.arange(1, steps + 1))
        return {p: np.asarray(v)[None, :] for p, v in zip(("a", "b", "k", "mu"), unpack(z))}
