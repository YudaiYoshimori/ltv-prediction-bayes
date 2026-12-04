# src/abe_model.py
import numpy as np
from scipy.special import logsumexp

EPS = 1e-12

class AbeModel:
    """
    Abe model core (NumPy implementation).
    Implements the likelihood terms used in the notebook / paper:
      - G(t) = sigmoid(f(t))
      - g(t) = f'(t) * G(t) * (1-G(t))
      - survival S(t|mu) = exp(-mu * t)  (mu is a per-day churn rate)
    b must be positive so that G is a distribution function. G(0) > 0 is read
    as the probability of buying again immediately.
    Inputs:
      - intervals: 1D array of inter-purchase times (tau_1, tau_2, ...)
      - playtimes: array same length as intervals (per-interval playtime features)
      - playtime_last: scalar (playtime during recency)
      - T: observation window from first purchase to cutoff (days)
      - recency: days from last purchase to cutoff
    """

    def __init__(self, trapz_n: int = 200):
        self.trapz_n = int(trapz_n)  # number of quadrature points
        self._nodes, self._weights = np.polynomial.legendre.leggauss(self.trapz_n)

    @staticmethod
    def sigmoid(x):
        # numerically stable sigmoid
        x = np.asarray(x)
        out = np.empty_like(x, dtype=float)
        pos = x >= 0
        neg = ~pos
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        exp_x = np.exp(x[neg])
        out[neg] = exp_x / (1.0 + exp_x)
        return out

    def f_t(self, a, b, k, t, playtime_feature):
        """
        f(t) = -a + b * t + k * playtime_feature
        - t: scalar or array
        - playtime_feature: scalar or array (broadcastable to t)
        """
        return -a + b * t + k * playtime_feature

    def G(self, a, b, k, t, playtime_feature):
        return self.sigmoid(self.f_t(a, b, k, t, playtime_feature))

    def df_dt(self, b):
        # For current model k is not time-dependent -> df/dt = b
        return b

    def g_density(self, a, b, k, t, playtime_feature):
        """
        g(t) = df/dt * G(t) * (1 - G(t))
        """
        Gt = self.G(a, b, k, t, playtime_feature)
        return np.maximum(self.df_dt(b) * Gt * (1.0 - Gt), EPS)

    def survival(self, mu, t):
        return np.exp(-mu * t)

    def log_survival_G(self, a, b, k, t, playtime_feature):
        """log(1 - G(t)), numerically stable"""
        return -np.logaddexp(0.0, self.f_t(a, b, k, t, playtime_feature))

    def log_censored_term(self, a, b, k, mu, recency, playtime_last):
        """
        log[ (1 - G(r)) + int_0^r mu * exp(mu * (r - x)) * (1 - G(x)) dx ],  r = recency
        First part: still active at the cutoff and not yet bought again.
        Second part: left at time x after the last purchase, before buying again.
        """
        log_alive = float(self.log_survival_G(a, b, k, recency, playtime_last))
        if recency <= 0:
            return log_alive
        # Gauss-Legendre; beyond 40 / mu the integrand is negligible
        upper = min(float(recency), 40.0 / mu)
        x = 0.5 * upper * (self._nodes + 1.0)
        log_w = np.log(0.5 * upper * self._weights)
        log_terms = (log_w + np.log(mu) + mu * (recency - x)
                     + self.log_survival_G(a, b, k, x, playtime_last))
        return float(np.logaddexp(log_alive, logsumexp(log_terms)))

    def log_likelihood(self, a, b, k, mu, intervals, recency, T, playtimes, playtime_last):
        """
        log L = sum_i log g(tau_i) - mu * T + log_censored_term(recency)

        Arguments:
          - intervals: array-like of inter-purchase times (length n)
          - playtimes: array-like length n (or length 1)
          - playtime_last: scalar (playtime during recency)
          - recency: days from last purchase to cutoff
          - T: days from first purchase to cutoff
        """
        intervals = np.asarray(intervals, dtype=float)
        playtimes = np.asarray(playtimes, dtype=float)
        if intervals.size != playtimes.size:
            if playtimes.size == 1:
                playtimes = np.repeat(playtimes, intervals.size)
            else:
                raise ValueError("intervals and playtimes must have same length")

        # log g = log b + log G + log(1 - G)
        f = self.f_t(a, b, k, intervals, playtimes)
        llh_intervals = np.sum(np.log(b) - np.logaddexp(0.0, -f) - np.logaddexp(0.0, f))
        llh_lifetime = -mu * T
        # one censored term per customer (the open interval after the last purchase)
        llh_censored = self.log_censored_term(a, b, k, mu, recency, playtime_last)

        return float(llh_intervals + llh_lifetime + llh_censored)

    def neg_log_likelihood_for_scipy(self, params, intervals, recency, T, playtimes, playtime_last):
        """
        Scipy interface: params = [a, b, k, mu]
        """
        a, b, k, mu = params
        if mu <= 0 or b <= 0:
            return 1e12 + np.sum(np.square(params))  # large penalty
        return -self.log_likelihood(a, b, k, mu, intervals, recency, T, playtimes, playtime_last)
