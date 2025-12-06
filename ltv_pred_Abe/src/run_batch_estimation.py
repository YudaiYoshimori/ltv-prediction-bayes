import pandas as pd
import numpy as np
from tqdm import tqdm

from .abe_model import AbeModel
from .map_estimator import MAPEstimator
from .cltv_predictor import CLTVPredictor


class BatchEstimator:
    """
    Run MAP estimation for all customers and compute marketing KPIs:
        - next month purchase probability
        - expected annual purchase count
        - CLTV
    """

    def __init__(self, df: pd.DataFrame, horizon_days=365, next_month_days=30):
        """
        df columns:
            user_id
            purchase_time (datetime)
            playtime
            amount
        """
        self.df = df.copy()
        self.df["purchase_time"] = pd.to_datetime(self.df["purchase_time"])
        self.horizon_days = horizon_days
        self.next_month_days = next_month_days

        self.model = AbeModel()
        self.predictor = CLTVPredictor(self.model)

    def _extract_user_data(self, user_id):
        d = self.df[self.df["user_id"] == user_id].sort_values("purchase_time")

        # --- 購買間隔 ---
        times = d["purchase_time"].values
        intervals = np.diff(times).astype("timedelta64[D]").astype(int)

        # --- プレイ時間 ---
        play = d["playtime"].fillna(0).values
        playtimes = play[:-1]
        playtime_last = play[-1]

        # --- T & recency ---
        first_time = times[0]
        last_time = times[-1]
        T = (last_time - first_time).astype("timedelta64[D]").astype(int)

        recency = (pd.Timestamp.now() - last_time).days

        # --- 購買金額（平均購買額算出に使用） ---
        avg_amount = d["amount"].mean()

        return intervals, playtimes, playtime_last, T, recency, avg_amount

    def run(self):
        results = []

        for user_id in tqdm(self.df["user_id"].unique()):
            try:
                intervals, playtimes, playtime_last, T, recency, avg_amount = \
                    self._extract_user_data(user_id)

                if len(intervals) < 1:
                    continue

                estimator = MAPEstimator(abe_model=self.model)
                res = estimator.fit(
                    intervals=intervals,
                    playtimes=playtimes,
                    playtime_last=playtime_last,
                    T=T,
                    recency=recency
                )

                params = (
                    res.theta_map["a"],
                    res.theta_map["b"],
                    res.theta_map["k"],
                    res.theta_map["mu"]
                )

                # --- KPI算出 ---
                next_prob = self.predictor.purchase_prob(
                    params, self.next_month_days, playtime_last
                )

                exp_purchase_year = self.predictor.expected_purchases(
                    params, horizon_days=self.horizon_days
                )

                cltv = self.predictor.cltv(
                    params,
                    horizon_days=self.horizon_days,
                    avg_order_value=avg_amount
                )

                results.append({
                    "user_id": user_id,
                    "a": params[0],
                    "b": params[1],
                    "k": params[2],
                    "mu": params[3],
                    "next_month_purchase_prob": next_prob,
                    "expected_annual_purchase_count": exp_purchase_year,
                    "cltv": cltv,
                })

            except Exception as e:
                print(f"Error for user_id={user_id}: {e}")

        return pd.DataFrame(results)
