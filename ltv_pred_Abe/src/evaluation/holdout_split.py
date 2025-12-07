import pandas as pd

class HoldoutSplitter:
    """
    時系列データを学習期間 / テスト期間に分割する。
    """

    @staticmethod
    def split_by_time(df, date_col="date", holdout_days=30):
        """
        Parameters
        ----------
        df : DataFrame
            取引レコードなどのタイムスタンプ付きのデータ
        date_col : str
            日付カラム
        holdout_days : int
            ホールドアウト期間（例：30日 = 1か月）

        Returns
        -------
        train_df, test_df
        """

        df = df.sort_values(date_col)
        cutoff = df[date_col].max() - pd.Timedelta(days=holdout_days)

        train_df = df[df[date_col] <= cutoff]
        test_df = df[df[date_col] > cutoff]

        return train_df, test_df
