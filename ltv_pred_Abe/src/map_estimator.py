# src/map_estimator.py
import numpy as np
from scipy.optimize import minimize
from typing import Tuple, Optional
from .abe_model import AbeModel

class MAPEstimator:
    """
    MAP estimator using SciPy L-BFGS-B.
    We optimize negative log-posterior = -loglik + prior_penalty.
    Priors: independent zero-mean Gaussian on (a,b,k) and weak prior on mu (log-scale could be used).
    """

    def __init__(self,
                 trapz_n: int = 200,
                 prior_scales: Optional[dict] = None,
                 bounds: Optional[list] = None):
        self.model = AbeModel(trapz_n=trapz_n)
        if prior_scales is None:
            prior_scales = {"a": 10.0, "b": 10.0, "k": 10.0, "mu": 2.0}
        self.prior_scales = prior_scales

        if bounds is None:
            bounds = [(-10.0, 10.0),  # a
                      (1e-6, 1.0),    # b > 0 so that G is a distribution function
                      (-10.0, 10.0),  # k
                      (1e-6, 5.0)]    # mu positive
        self.bounds = bounds

    def _neg_log_prior(self, params):
        a, b, k, mu = params
        # Gaussian priors for a,b,k; for mu use Gaussian on log(mu) approximation by penalizing (mu - 0.1)^2 maybe
        pa = 0.5 * (a / self.prior_scales["a"]) ** 2
        pb = 0.5 * (b / self.prior_scales["b"]) ** 2
        pk = 0.5 * (k / self.prior_scales["k"]) ** 2
        # penalize extreme mu values softly
        pmu = 0.5 * ((np.log(mu + 1e-12)) / self.prior_scales["mu"]) ** 2
        return pa + pb + pk + pmu

    def _objective(self, params, intervals, recency, T, playtimes, playtime_last):
        # negative log posterior = negative loglik + neg log prior
        nll = self.model.neg_log_likelihood_for_scipy(params, intervals, recency, T, playtimes, playtime_last)
        prior = self._neg_log_prior(params)
        return nll + prior

    def estimate(self,
                 intervals,
                 recency,
                 T,
                 playtimes,
                 playtime_last,
                 init_params: Optional[np.ndarray] = None,
                 options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """
        Run MAP estimation for a single user.
        Returns (theta_map, result_dict)
        """

        intervals = np.asarray(intervals, dtype=float)
        playtimes = np.asarray(playtimes, dtype=float)

        if init_params is None:
            init_params = np.array([0.5, 0.01, 0.0, 0.1], dtype=float)

        if options is None:
            options = {"maxiter": 1000}

        res = minimize(
            fun=self._objective,
            x0=init_params,
            args=(intervals, recency, T, playtimes, playtime_last),
            method="L-BFGS-B",
            bounds=self.bounds,
            options=options
        )

        theta_map = res.x
        info = {"success": res.success, "status": res.status, "nit": res.nit, "fun": res.fun}
        return theta_map, info
