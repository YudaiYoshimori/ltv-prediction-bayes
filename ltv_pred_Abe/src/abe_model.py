# src/abe_model.py
import numpy as np

EPS = 1e-12

class AbeModel:
    """
    Abe model core (NumPy implementation).
    Implements the likelihood terms used in the notebook / paper:
      - G(t) = sigmoid(f(t))
      - g(t) = f'(t) * G(t) * (1-G(t))
      - survival S(t|mu) = exp(-mu * t)
    Inputs:
      - intervals: 1D array of inter-purchase times (tau_1, tau_2, ...)
      - playtimes: array same length as intervals (per-interval playtime features)
      - playtime_last: scalar (playtime during recency)
      - T: observation window from first purchase to cutoff (days)
      - recency: days from last purchase to cutoff
    """

    def __init__(self, trapz_n: int = 200):
        self.trapz_n = int(trapz_n)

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

    def integral_term(self, a, b, k, mu, recency, playtime_last):
        """
        Integral: ∫_0^{recency} mu * exp(-mu x) / (1 + exp(-f(x))) dx
        We compute denom = 1 + exp(-f(x)) = 1 / sigmoid(f(x))
        But to be numerically stable, compute 1/(1+exp(-f)) = sigmoid(f)
        So integrand = mu * exp(-mu x) * sigmoid(f(x))
        where f(x) uses playtime_last as the playtime feature during recency
        """
        if recency <= 0:
            return 0.0
        x = np.linspace(0.0, recency, self.trapz_n)
        # during recency use playtime_last (scalar)
        fvals = self.f_t(a, b, k, x, playtime_last)
        sigmoid_vals = self.sigmoid(fvals)
        integrand = mu * np.exp(-mu * x) * sigmoid_vals
        return np.trapz(integrand, x)

    def log_likelihood(self, a, b, k, mu, intervals, recency, T, playtimes, playtime_last):
        """
        Compute scalar log-likelihood as in notebook:
          llh_first = sum log g(intervals_i | ...)
          llh_second = - mu * T
          llh_third = sum log( (1 - G(interval_i)) + exp(mu * recency) * integral )
        Arguments:
          - intervals: array-like of inter-purchase times (length n)
          - playtimes: array-like length n (or length n matching intervals)
          - playtime_last: scalar (playtime during recency)
          - recency: scalar
          - T: observation window scalar
        Returns:
          scalar log-likelihood (float)
        """
        intervals = np.asarray(intervals, dtype=float)
        playtimes = np.asarray(playtimes, dtype=float)
        if intervals.size != playtimes.size:
            # if playtimes provided as per-purchase but different length, try broadcasting last
            if playtimes.size == 1:
                playtimes = np.repeat(playtimes, intervals.size)
            else:
                raise ValueError("intervals and playtimes must have same length")

        # First term: sum log g(interval_i)
        g_vals = self.g_density(a, b, k, intervals, playtimes)
        llh_first = np.sum(np.log(g_vals + EPS))

        # Second term: - mu * T
        llh_second = - mu * T

        # Third term: sum log( (1 - G(interval_i)) + exp(mu * recency) * integral )
        G_vals = self.G(a, b, k, intervals, playtimes)
        integral = self.integral_term(a, b, k, mu, recency, playtime_last)  # scalar
        inside = (1.0 - G_vals) + np.exp(mu * recency) * integral
        inside = np.maximum(inside, EPS)
        llh_third = np.sum(np.log(inside))

        return llh_first + llh_second + llh_third

    def neg_log_likelihood_for_scipy(self, params, intervals, recency, T, playtimes, playtime_last):
        """
        Scipy interface: params = [a, b, k, log_mu]
        We'll keep mu positive directly so params = [a,b,k,mu]
        """
        a, b, k, mu = params
        # ensure mu > 0
        if mu <= 0:
            return 1e12 + np.sum(np.square(params))  # large penalty
        ll = self.log_likelihood(a, b, k, mu, intervals, recency, T, playtimes, playtime_last)
        return -float(ll)
