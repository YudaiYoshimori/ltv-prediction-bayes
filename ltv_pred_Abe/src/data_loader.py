# src/simulator.py
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

EPS = 1e-12

class AbeSimulator:
    """
    Simulator that draws from the same process AbeModel estimates:
      - first purchase at day 0
      - lifetime ~ Exponential(mu)
      - each interval has CDF G(t) = sigmoid(-a + b * t + k * z), i.e. it is
        max(0, Logistic(location=(a - k * z) / b, scale=1 / b)),
        with the covariate z drawn at the start of the interval
    Purchases are recorded while the customer is alive and inside the window.
    """

    def __init__(self, rng: Optional[np.random.Generator] = None):
        self.rng = rng if rng is not None else np.random.default_rng()

    def simulate_one_user(self,
                          user_id: int,
                          true_params: Dict[str, float],
                          observation_window: int = 365,
                          base_playtime: float = 0.5,
                          exp_log_m: float = 4.0,
                          exp_omega_sq: float = 0.5) -> Dict[str, Any]:
        a = float(true_params["a"])
        b = float(true_params["b"])
        k = float(true_params["k"])
        mu = float(true_params["mu"])
        churn_time = self.rng.exponential(1.0 / mu) if mu > 0 else np.inf
        end = min(churn_time, float(observation_window))

        def amount():
            return float(np.exp(self.rng.normal(exp_log_m, np.sqrt(exp_omega_sq))))

        t = 0.0
        purchase_days: List[float] = [0.0]
        intervals: List[float] = []
        playtimes: List[float] = []
        expenditures: List[float] = [amount()]
        while True:
            z = float(base_playtime * self.rng.uniform(0.0, 2.0))
            tau = max(0.0, float(self.rng.logistic((a - k * z) / b, 1.0 / b)))
            if t + tau > end:
                break
            t += tau
            intervals.append(tau)
            playtimes.append(z)
            purchase_days.append(t)
            expenditures.append(amount())

        return {
            "user_id": int(user_id),
            "intervals": intervals,
            "playtimes": playtimes,
            "playtime_last": z,  # covariate of the interval still open at the cutoff
            "recency": float(observation_window - t),
            "T": float(observation_window),
            "expenditures": expenditures,
            "true_params": {"a": a, "b": b, "k": k, "mu": mu},
            "purchase_days": purchase_days,
        }

    def simulate_population(self,
                            n_users: int,
                            true_param_generator: Optional[callable] = None,
                            observation_window: int = 365,
                            base_playtime_scale: float = 0.5,
                            exp_log_m: float = 4.0,
                            exp_omega_sq: float = 0.5) -> pd.DataFrame:
        """
        Simulate a population of users. Returns DataFrame where each row is a user's feature dict.
        """

        rows = []
        for i in range(n_users):
            if true_param_generator is None:
                base = {"a": 3.0, "b": 0.1, "k": 0.5, "mu": 0.003}
                delta = self.rng.normal(scale=[0.3, 0.01, 0.1, 0.0005])
                tp = {k: float(base[k] + delta[idx]) for idx, k in enumerate(["a", "b", "k", "mu"])}
                tp["mu"] = max(1e-4, tp["mu"])
            else:
                tp = true_param_generator(i)

            r = self.simulate_one_user(
                user_id=i,
                true_params=tp,
                observation_window=observation_window,
                base_playtime=base_playtime_scale,
                exp_log_m=exp_log_m,
                exp_omega_sq=exp_omega_sq
            )
            rows.append(r)

        # flatten for DataFrame
        df_rows = []
        for r in rows:
            df_rows.append({
                "user_id": r["user_id"],
                "intervals": r["intervals"],
                "playtimes": r["playtimes"],  # aligned with intervals
                "playtime_last": r["playtime_last"],
                "recency": r["recency"],
                "T": r["T"],
                "expenditures": r["expenditures"],
                "true_a": r["true_params"]["a"],
                "true_b": r["true_params"]["b"],
                "true_k": r["true_params"]["k"],
                "true_mu": r["true_params"]["mu"],
                "purchase_days": r["purchase_days"],
            })
        return pd.DataFrame(df_rows)
