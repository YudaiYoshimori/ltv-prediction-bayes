# src/cltv_predictor.py
import numpy as np
from scipy.integrate import quad
from typing import Optional
from .abe_model import AbeModel

class CLTVPredictor:
    """
    CLTV calculator which uses AbeModel's g(t) to compute expected purchases
    and a log-normal expenditure model to compute expected order value.
    """

    def __init__(self, trapz_n: int = 300):
        self.model = AbeModel(trapz_n=trapz_n)

    def next_month_purchase_prob(self, params, playtime_last, delta_t: float = 30.0):
        """
        Compute probability of purchase at exactly delta_t (or within delta_t day?) 
        Here we interpret as probability density integrated over [0,delta_t] vs point.
        For consistency with original notebook, we return G(delta_t) (cumulative probability)
        """
        a, b, k, mu = params
        # Use playtime_last as feature at t=delta_t if needed. For more precise model,
        # pass appropriate playtime at delta_t.
        G = self.model.G(a, b, k, delta_t, playtime_last)
        return float(G)

    def expected_purchases_horizon(self, params, playtime_last, horizon_days: float = 365.0, nsamples: int = 300):
        """
        Numerically integrate g(t) from 0 to horizon_days.
        We need a playtime schedule; if only playtime_last scalar is provided, we assume constant playtime feature.
        """
        a, b, k, mu = params

        def integrand(t):
            # assume playtime feature equal to playtime_last (conservative)
            return self.model.g_density(a, b, k, t, playtime_last)

        # numerical integration using quad may be more accurate but slower
        # here we use numpy trapz over a fine grid
        tgrid = np.linspace(0.0, horizon_days, nsamples)
        vals = integrand(tgrid)
        return float(np.trapz(vals, tgrid))

    def expected_order_value(self, expenditures: Optional[np.ndarray] = None, log_m: Optional[float] = None, omega_sq: Optional[float] = None):
        """
        If expenditures provided, estimate log-normal parameters (log_m, omega_sq).
        Otherwise, require log_m and omega_sq.
        Returns expected order value E[X] = exp(log_m + omega_sq / 2)
        """
        if expenditures is not None:
            ex = np.asarray(expenditures, dtype=float)
            logs = np.log(ex + 1e-9)
            log_m = float(np.mean(logs))
            omega_sq = float(np.var(logs, ddof=1))
        elif log_m is None or omega_sq is None:
            raise ValueError("Provide expenditures or log_m and omega_sq")
        return float(np.exp(log_m + 0.5 * omega_sq))

    def compute_cltv(self, params, playtime_last, horizon_days: float = 365.0, expenditures: Optional[np.ndarray] = None, discount_rate: float = 0.15):
        """
        CLTV = expected_purchases * expected_order_value discounted
        Simple discounting using continuous rate: delta = ln(1+discount)
        Incorporate denominator mu + delta like original notebook.
        """
        a, b, k, mu = params
        # expected purchases over horizon
        exp_purchases = self.expected_purchases_horizon(params, playtime_last, horizon_days=horizon_days)
        # expected order value
        if expenditures is not None:
            eov = self.expected_order_value(expenditures=expenditures)
        else:
            # fallback: assume order value 1
            eov = 1.0

        delta = np.log(1.0 + discount_rate)
        # Following original notebook: cltv = (b / a) * m * exp(omega_sq/2) / (mu + delta)
        # But we use general formula: expected purchases * expected order value discounted approx:
        # Here we approximate discount by dividing by (1 + delta) per unit time aggregated in expected_purchases.
        cltv = exp_purchases * eov / (1.0 + delta)
        return float(cltv)
