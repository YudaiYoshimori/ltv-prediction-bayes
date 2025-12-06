import pandas as pd
import numpy as np


class AbeDataLoader:
    """
    Convert raw transaction log into Abe model inputs.
    Expected raw logs:
        user_id, purchase_time, playtime
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df["purchase_time"] = pd.to_datetime(self.df["purchase_time"])

    def get_user_data(self, user_id):
        d = self.df[self.df["user_id"] == user_id].sort_values("purchase_time")

        times = d["purchase_time"].values
        play = d["playtime"].fillna(0).values

        if len(times) < 1:
            raise ValueError("No data")

        intervals = np.diff(times).astype("timedelta64[D]").astype(int)
        playtimes = play[:-1]
        playtime_last = play[-1]

        first_time = times[0]
        last_time = times[-1]
        T = (last_time - first_time).astype("timedelta64[D]").astype(int)
        recency = (pd.Timestamp.now() - last_time).days

        return {
            "intervals": intervals,
            "playtimes": playtimes,
            "playtime_last": playtime_last,
            "T": T,
            "recency": recency,
        }
