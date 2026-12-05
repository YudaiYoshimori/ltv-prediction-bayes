# src/estimator_service.py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.map_estimator import MAPEstimator
from src.cltv_predictor import CLTVPredictor

class EstimatorService:
    """
    Batch MAP estimation service using the AbeModel / MAPEstimator / CLTVPredictor
    Expects features_df rows to contain:
      - user_id
      - intervals (list of inter-purchase days)
      - playtimes (list same length as intervals)
      - playtime_last (scalar)
      - recency (scalar days)
      - T (scalar days)
      - expenditures (optional list)
    """

    def __init__(self, n_jobs: int = 1):
        self.map_est = MAPEstimator()
        self.cltv = CLTVPredictor()
        self.n_jobs = n_jobs

    def _fit_one(self, row):
        try:
            user_id = int(row["user_id"])
            intervals = row["intervals"]
            playtimes = row.get("playtimes", intervals)
            playtime_last = float(row.get("playtime_last", playtimes[-1] if len(playtimes) > 0 else 0.0))
            recency = float(row.get("recency", 0.0))
            T = float(row.get("T", np.sum(intervals) + recency))
            expenditures = row.get("expenditures", None)

            theta_map, info = self.map_est.estimate(
                intervals=intervals,
                recency=recency,
                T=T,
                playtimes=playtimes,
                playtime_last=playtime_last
            )

            a, b, k, mu = theta_map.tolist()

            next_month_prob = self.cltv.next_month_purchase_prob(theta_map, playtime_last, recency, delta_t=30.0)
            cltv_val = self.cltv.compute_cltv(theta_map, playtime_last, recency, horizon_days=365.0, expenditures=expenditures)

            return {
                "user_id": user_id,
                "a": float(a),
                "b": float(b),
                "k": float(k),
                "mu": float(mu),
                "converged": bool(info.get("success", False)),
                "nll": float(info.get("fun", np.nan)),
                "next_month_purchase_prob": float(next_month_prob),
                "cltv": float(cltv_val)
            }
        except Exception as e:
            return {"user_id": row.get("user_id", None), "error": str(e)}

    def train_batch_from_features_df(self, features_df: pd.DataFrame, parallel: bool = False):
        rows = []
        if parallel and self.n_jobs > 1:
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(self._fit_one)(row[1]) for row in features_df.iterrows()
            )
            rows = results
        else:
            for _, r in features_df.iterrows():
                rows.append(self._fit_one(r))
        return rows
