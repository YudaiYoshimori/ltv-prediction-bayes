# src/cltv_predictor.py
import numpy as np
from typing import Optional
from .abe_model import AbeModel

DAYS_PER_YEAR = 365.0


class CLTVPredictor:
    """
    Forecasts for one customer, conditional on `recency` days having passed
    since the last purchase without a new one.

    params = (a, b, k, mu); time is in days. Future intervals are assumed to
    keep the covariate value `playtime_last`.
    """

    def __init__(self, trapz_n: int = 300, step_days: float = 0.25):
        self.model = AbeModel(trapz_n=trapz_n)
        self.step_days = float(step_days)

    def _surv(self, params, t, playtime):
        """1 - G(t)"""
        a, b, k, _ = params
        return np.exp(self.model.log_survival_G(a, b, k, t, playtime))

    def _bracket(self, params, playtime_last, recency):
        a, b, k, mu = params
        log_value = self.model.log_censored_term(a, b, k, mu, recency, playtime_last)
        return np.exp(min(log_value, 700.0))  # avoid overflow; the ratio is ~0 there

    def probability_alive(self, params, playtime_last, recency):
        """P(customer has not churned at the cutoff | no purchase for `recency` days)"""
        return float(self._surv(params, recency, playtime_last)
                     / self._bracket(params, playtime_last, recency))

    def next_month_purchase_prob(self, params, playtime_last, recency, delta_t: float = 30.0):
        """
        P(at least one purchase within the next delta_t days)
          = int_0^delta_t exp(-mu s) g(recency + s) ds / bracket(recency)
        """
        mu = params[3]
        n = max(1, int(np.ceil(delta_t / self.step_days)))
        s = np.linspace(0.0, delta_t, n + 1)
        mass = -np.diff(self._surv(params, recency + s, playtime_last))
        mid = 0.5 * (s[1:] + s[:-1])
        return float(np.sum(np.exp(-mu * mid) * mass) / self._bracket(params, playtime_last, recency))

    def expected_purchases_horizon(self, params, playtime_last, recency,
                                   horizon_days: float = 365.0, discount_rate: float = 0.0):
        """
        Expected number of purchases (repeat purchases included) in the next
        horizon_days, each discounted at the annual rate `discount_rate`.

        Solves the renewal equation m = first + m * next on a time grid, where
        both densities are thinned by churn and discounting.
        """
        mu = params[3]
        n = max(1, int(np.ceil(horizon_days / self.step_days)))
        h = horizon_days / n
        t = np.arange(n + 1) * h
        edges = np.concatenate(([0.0], t + 0.5 * h))
        decay = np.exp(-(mu + np.log1p(discount_rate) / DAYS_PER_YEAR) * t)

        # first future purchase (conditional on the observed recency)
        first = -np.diff(self._surv(params, recency + edges, playtime_last))
        first = first * decay / self._bracket(params, playtime_last, recency)

        # every later interval starts fresh; bin 0 includes the mass G(0)
        surv = self._surv(params, edges[1:], playtime_last)
        later = np.concatenate(([1.0 - surv[0]], -np.diff(surv))) * decay

        m = np.zeros(n + 1)
        for j in range(n + 1):
            m[j] = (first[j] + np.dot(later[1:j + 1], m[:j][::-1])) / (1.0 - later[0])
        # the last bin straddles the horizon, so count half of it
        return float(m[:-1].sum() + 0.5 * m[-1])

    def expected_order_value(self, expenditures: Optional[np.ndarray] = None, log_m: Optional[float] = None, omega_sq: Optional[float] = None):
        """
        If expenditures provided, estimate log-normal parameters (log_m, omega_sq).
        Otherwise, require log_m and omega_sq.
        Returns expected order value E[X] = exp(log_m + omega_sq / 2)
        """
        if expenditures is not None:
            ex = np.asarray(expenditures, dtype=float)
            if ex.size == 0:
                return float("nan")
            logs = np.log(ex + 1e-9)
            log_m = float(np.mean(logs))
            omega_sq = float(np.var(logs, ddof=1)) if ex.size > 1 else 0.0
        elif log_m is None or omega_sq is None:
            raise ValueError("Provide expenditures or log_m and omega_sq")
        return float(np.exp(log_m + 0.5 * omega_sq))

    def compute_cltv(self, params, playtime_last, recency, horizon_days: float = 365.0,
                     expenditures: Optional[np.ndarray] = None, discount_rate: float = 0.15):
        """
        CLTV = E[order value] * E[discounted number of purchases within the horizon]
        Without expenditures the order value is 1.
        """
        purchases = self.expected_purchases_horizon(
            params, playtime_last, recency, horizon_days=horizon_days, discount_rate=discount_rate)
        eov = 1.0 if expenditures is None else self.expected_order_value(expenditures=expenditures)
        return float(purchases * eov)
