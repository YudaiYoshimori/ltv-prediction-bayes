import numpy as np
import pandas as pd

class ParameterErrorMetrics:
    """
    推定パラメータ（MAP推定）とダミーデータの真値との差異を評価する。
    指標：RMSE, MAE, バイアス
    """

    @staticmethod
    def rmse(true, pred):
        true = np.array(true)
        pred = np.array(pred)
        return np.sqrt(np.mean((true - pred) ** 2))

    @staticmethod
    def mae(true, pred):
        true = np.array(true)
        pred = np.array(pred)
        return np.mean(np.abs(true - pred))

    @staticmethod
    def bias(true, pred):
        true = np.array(true)
        pred = np.array(pred)
        return np.mean(pred - true)

    @staticmethod
    def evaluate_parameters(true_params_df, est_params_df):
        """
        Parameters
        ----------
        true_params_df : DataFrame
            真値（ダミーデータ生成に使用したパラメータ）
        est_params_df : DataFrame
            推定されたMAPパラメータ

        Returns
        -------
        DataFrame: RMSE / MAE / バイアス の一覧
        """
        metrics = {}

        for col in ["a", "b", "k", "mu"]:
            metrics[col] = {
                "rmse": ParameterErrorMetrics.rmse(true_params_df[col], est_params_df[col]),
                "mae": ParameterErrorMetrics.mae(true_params_df[col], est_params_df[col]),
                "bias": ParameterErrorMetrics.bias(true_params_df[col], est_params_df[col])
            }

        return pd.DataFrame(metrics).T
