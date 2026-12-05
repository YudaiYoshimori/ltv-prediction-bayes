"""
Lightweight daily model with weather, for about 10,000 customers.

Time is discrete (days, at most one purchase a day). For customer i who has not
bought for s - 1 days, on a day with weather x:

    P(buy) = 1 - (1 + exp(-a + b (s - 1) + beta . x)) / (1 + exp(-a + b s + beta . x))
    P(churn, checked before buying) = 1 - exp(-mu)

With constant x this is the survival curve of AbeModel (without the mass at 0).
a, log b, log mu differ by customer and share a normal population distribution.
beta (weather effect on the purchase pace) is common to all customers.
Churn does not depend on the weather.

Estimation is empirical Bayes with a Laplace approximation (no MCMC): each
customer's posterior mode, a joint Newton step for beta, then an update of the
population mean and spread.
"""
from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)

CHUNK = 2000                      # customers per batch, to bound memory
MAX_SINCE = 200                   # forecasts treat longer silences as this long


@dataclass
class DailyData:
    """purchases: (n_customers, n_days) 0/1. weather: (n_regions, n_days, n_features)."""
    purchases: np.ndarray
    weather: np.ndarray
    region: np.ndarray

    def __post_init__(self):
        y = np.asarray(self.purchases).astype(bool)
        if not y.any(axis=1).all():
            raise ValueError("every customer needs at least one purchase")
        n, days = y.shape
        t = np.arange(days)
        seen = np.maximum.accumulate(np.where(y, t, -1), axis=1)
        previous = np.concatenate([np.full((n, 1), -1), seen[:, :-1]], axis=1)  # last buy before t
        last = seen[:, -1]
        self.purchases = y
        self.since = np.where(previous >= 0, t - previous, 1)     # s on day t
        self.active = previous >= 0                               # days after the first purchase
        self.between = self.active & (t <= last[:, None])         # ... up to the last purchase
        self.tail = t > last[:, None]                             # ... after it
        self.recency = days - 1 - last


def log_no_buy(a, b, eta, since):
    """log P(no purchase today)."""
    return jax.nn.softplus(-a + b * (since - 1) + eta) - jax.nn.softplus(-a + b * since + eta)


def log_likelihood(theta, beta, x, since, buy, between, tail):
    """One customer. theta = (a, log b, log mu), x = (n_days, n_features)."""
    a, b, mu = theta[0], jnp.exp(theta[1]), jnp.exp(theta[2])
    keep = jnp.minimum(log_no_buy(a, b, x @ beta, since), -1e-12)
    # up to the last purchase: alive every day, buy or not
    observed = jnp.sum(jnp.where(between, jnp.where(buy, jnp.log(-jnp.expm1(keep)), keep) - mu, 0.0))
    # after it: either still alive and silent, or churned on one of those days
    quiet = jnp.cumsum(jnp.where(tail, keep - mu, 0.0))
    before = quiet - jnp.where(tail, keep - mu, 0.0)
    churn_on_day = jnp.where(tail, before + jnp.log(-jnp.expm1(-mu)), -jnp.inf)
    still_alive = quiet[-1]
    return observed + logsumexp(jnp.append(churn_on_day, still_alive))


def _log_post(joint, x, since, buy, between, tail, mean, sd):
    theta, beta = joint[:3], joint[3:]
    return (log_likelihood(theta, beta, x, since, buy, between, tail)
            - 0.5 * jnp.sum(((theta - mean) / sd) ** 2))


_AXES = (0, None, 0, 0, 0, 0, 0, None, None)


def _one_derivatives(theta, beta, region, weather, since, buy, between, tail, mean, sd):
    args = (jnp.concatenate([theta, beta]), weather[region], since, buy, between, tail, mean, sd)
    value, grad = jax.value_and_grad(_log_post)(*args)
    return value, grad, jax.hessian(_log_post)(*args)


def _one_value(theta, beta, region, weather, since, buy, between, tail, mean, sd):
    return _log_post(jnp.concatenate([theta, beta]), weather[region], since, buy, between, tail, mean, sd)


_derivatives = jax.jit(jax.vmap(_one_derivatives,
                                in_axes=(0, None, 0, None, 0, 0, 0, 0, None, None)))
_values = jax.jit(jax.vmap(_one_value, in_axes=(0, None, 0, None, 0, 0, 0, 0, None, None)))


def _batches(data: DailyData):
    for start in range(0, len(data.region), CHUNK):
        part = slice(start, start + CHUNK)
        yield part, (data.since[part], data.purchases[part], data.between[part], data.tail[part])


def _evaluate(fn, theta, beta, data, mean, sd):
    weather = jnp.asarray(data.weather, dtype=float)
    out = [fn(theta[part], beta, data.region[part], weather, *arrays, mean, sd)
           for part, arrays in _batches(data)]
    if isinstance(out[0], tuple):
        return [np.concatenate([np.asarray(o[i]) for o in out]) for i in range(len(out[0]))]
    return np.concatenate([np.asarray(o) for o in out])


def _positive_definite(h, floor=1e-3):
    """Symmetric matrices (n, k, k) with |eigenvalues|, at least `floor`."""
    w, v = np.linalg.eigh(h)
    return (v * np.maximum(np.abs(w), floor)[:, None, :]) @ np.swapaxes(v, 1, 2)


def _capped(step, limit):
    """Shorten whole vectors (not single coordinates) longer than `limit`."""
    length = np.linalg.norm(step, axis=-1, keepdims=True)
    return step * np.minimum(1.0, limit / np.maximum(length, 1e-12))


class WeatherModel:
    def __init__(self, max_iter: int = 80, tol: float = 2e-3):
        self.max_iter, self.tol = max_iter, tol

    def fit(self, data: DailyData, update_population: bool = True) -> "WeatherModel":
        """update_population=False keeps mean, sd and beta (scoring only)."""
        n, k = len(data.region), data.weather.shape[2]
        if update_population:
            rate = data.purchases.sum() / data.active.sum()
            self.mean = np.array([2.0, np.log(max(4 * rate, 0.02)), np.log(0.003)])
            self.sd = np.array([1.0, 0.7, 1.0])
            self.beta = np.zeros(k)
        theta = np.tile(self.mean, (n, 1))
        fit_beta = update_population and k > 0
        damping, beta_damping = np.full(n, 1e-2), 1e-2      # Levenberg-Marquardt
        self.converged = False
        for self.n_iter in range(1, self.max_iter + 1):
            value, grad, hess = _evaluate(_derivatives, theta, self.beta, data, self.mean, self.sd)
            g_t, g_b = grad[:, :3], grad[:, 3:].sum(axis=0) - self.beta      # beta ~ N(0, 1)
            h_tt = _positive_definite(-hess[:, :3, :3])
            h_tb = -hess[:, :3, 3:]
            inv = np.linalg.inv(h_tt + damping[:, None, None] * np.eye(3))
            beta_step, newton = np.zeros(k), np.zeros(k)
            if fit_beta:
                # Newton step for beta, allowing for the customers moving with it
                h_bb = -hess[:, 3:, 3:].sum(axis=0) + np.eye(k)
                schur = h_bb - np.einsum("nik,nij,njl->kl", h_tb, inv, h_tb)
                schur = _positive_definite(schur[None])[0]
                right = g_b - np.einsum("nik,nij,nj->k", h_tb, inv, g_t)
                newton = np.linalg.solve(schur, right)
                beta_step = _capped(np.linalg.solve(schur + beta_damping * np.diag(np.diag(schur)), right), 0.3)
            step = _capped(np.einsum("nij,nj->ni", inv, g_t - h_tb @ beta_step), 1.0)
            new_beta = self.beta + beta_step
            trial = _evaluate(_values, theta + step, new_beta, data, self.mean, self.sd)
            if beta_step.any():
                stayed = _evaluate(_values, theta, new_beta, data, self.mean, self.sd)
                gain = (np.maximum(trial, stayed).sum() - value.sum()
                        - 0.5 * (np.sum(new_beta ** 2) - np.sum(self.beta ** 2)))
                if gain >= -1e-6:
                    beta_damping = max(beta_damping / 3, 1e-6)
                else:               # reject the beta step, move the customers only
                    beta_damping = min(beta_damping * 10, 1e6)
                    new_beta, stayed = self.beta, value
                    step = _capped(np.einsum("nij,nj->ni", inv, g_t), 1.0)
                    trial = _evaluate(_values, theta + step, new_beta, data, self.mean, self.sd)
            else:
                stayed = value
            better = trial >= stayed - 1e-9
            damping = np.clip(np.where(better, damping / 3, damping * 10), 1e-6, 1e6)
            moved = np.where(better[:, None], step, 0.0)
            theta, self.beta = theta + moved, new_beta
            change = max(np.abs(newton).max(initial=0.0), np.mean(np.abs(moved)))
            if update_population and self.n_iter > 3:
                new_mean = theta.mean(axis=0)
                cov = np.linalg.inv(h_tt)
                spread = ((theta - new_mean) ** 2 + np.diagonal(cov, axis1=1, axis2=2)).mean(axis=0)
                new_sd = np.sqrt(np.clip(spread, 0.05 ** 2, 1.5 ** 2))
                change = max(change, np.abs(new_mean - self.mean).max(), np.abs(new_sd - self.sd).max())
                self.mean, self.sd = new_mean, new_sd
            unsettled = np.mean(np.abs(g_t).max(axis=1) > 0.5)
            if self.n_iter > 5 and change < self.tol and unsettled < 0.001:
                self.converged = True
                break
        _, _, hess = _evaluate(_derivatives, theta, self.beta, data, self.mean, self.sd)
        self.theta = theta
        self.cov = np.linalg.inv(_positive_definite(-hess[:, :3, :3]))
        return self

    def forecast(self, data: DailyData, future_weather, uncertainty: bool = False,
                 discount_rate: float = 0.15) -> dict:
        """
        future_weather: (n_regions, horizon, n_features), starting the day after the data.
        By default only each customer's posterior mode is used. uncertainty=True
        averages over 6 points of the approximate posterior (about 6 times slower;
        it was not more accurate on dummy data).
        """
        if uncertainty:
            root = np.linalg.cholesky(self.cov) * np.sqrt(3.0)
            points = [(self.theta + sign * root[:, :, j], 1 / 6)
                      for j in range(3) for sign in (1, -1)]
        else:
            points = [(self.theta, 1.0)]
        future = jnp.asarray(future_weather, dtype=float)
        total = None
        for theta, weight in points:
            out = {}
            for part, arrays in _batches(data):
                res = _forecasts(theta[part], self.beta, data.region[part],
                                 jnp.asarray(data.weather, dtype=float), future,
                                 data.recency[part], *arrays, discount_rate)
                for name, v in res.items():
                    out.setdefault(name, []).append(np.asarray(v))
            out = {name: weight * np.concatenate(v) for name, v in out.items()}
            total = out if total is None else {name: total[name] + out[name] for name in total}
        return total


def _one_forecast(theta, beta, region, weather, future, recency, since, buy, between, tail, discount_rate):
    a, b, mu = theta[0], jnp.exp(theta[1]), jnp.exp(theta[2])
    # probability of being alive at the cutoff
    keep = jnp.minimum(log_no_buy(a, b, weather[region] @ beta, since), -1e-12)
    quiet = jnp.sum(jnp.where(tail, keep - mu, 0.0))
    total = log_likelihood(theta, beta, weather[region], since, buy, between, tail)
    only_observed = jnp.sum(jnp.where(between, jnp.where(buy, jnp.log(-jnp.expm1(keep)), keep) - mu, 0.0))
    alive = jnp.exp(quiet - (total - only_observed))

    s = jnp.arange(1, MAX_SINCE + 1)
    start = jnp.zeros(MAX_SINCE).at[jnp.minimum(recency, MAX_SINCE - 1)].set(alive)  # index = days since
    stay = jnp.exp(-mu)

    def day(carry, inputs):
        dist, waiting = carry
        eta, index = inputs
        no_buy = jnp.exp(log_no_buy(a, b, eta, s))
        dist = dist * stay
        bought = jnp.sum(dist * (1.0 - no_buy))
        quiet_mass = dist * no_buy
        moved = jnp.concatenate([jnp.array([bought]), quiet_mass[:-1]])
        moved = moved.at[-1].add(quiet_mass[-1])
        # paths with no purchase yet in the horizon, for "buys within 30 days"
        first = jnp.sum(waiting * stay * (1.0 - no_buy))
        quiet_wait = waiting * stay * no_buy
        waiting = jnp.concatenate([jnp.zeros(1), quiet_wait[:-1]]).at[-1].add(quiet_wait[-1])
        discount = jnp.exp(-jnp.log1p(discount_rate) * (index + 1) / 365.0)
        return (moved, waiting), (bought, first, bought * discount)

    eta = future[region] @ beta
    _, (bought, first, discounted) = jax.lax.scan(day, (start, start), (eta, jnp.arange(eta.shape[0])))
    return {"p_alive": alive, "p_buy_30d": jnp.sum(first[:30]),
            "purchases_28d": jnp.sum(bought[:28]), "discounted_purchases": jnp.sum(discounted)}


_forecasts = jax.jit(jax.vmap(_one_forecast,
                              in_axes=(0, None, 0, None, None, 0, 0, 0, 0, 0, None)))


def order_value(expenditures, prior_mean=None, prior_sd=None, noise_sd=None):
    """
    Expected amount per order for every customer, shrunk towards the population
    (normal-normal model of log amounts).
    """
    logs = [np.log(np.asarray(v, dtype=float)) for v in expenditures]
    count = np.array([len(v) for v in logs])
    means = np.array([v.mean() for v in logs])
    if noise_sd is None:
        ss = sum(((v - v.mean()) ** 2).sum() for v in logs)
        noise_sd = max(np.sqrt(ss / max(count.sum() - len(logs), 1)), 1e-3)
    if prior_mean is None:
        prior_mean = means.mean()
        prior_sd = np.sqrt(max(means.var() - np.mean(noise_sd ** 2 / count), 1e-4))
    precision = 1 / prior_sd ** 2 + count / noise_sd ** 2
    posterior = (prior_mean / prior_sd ** 2 + count * means / noise_sd ** 2) / precision
    return np.exp(posterior + 0.5 * (noise_sd ** 2 + 1 / precision))
