import pandas as pd
from .parameter_error_metrics import ParameterErrorMetrics
from .prediction_metrics import PredictionMetrics
from .holdout_split import HoldoutSplitter

class Evaluator:
    """
    評価を統合管理するサービスクラス
    """

    def evaluate_params(self, true_df, pred_df):
        """
        ダミーデータでの推定パラメータ評価
        """
        return ParameterErrorMetrics.evaluate_parameters(true_df, pred_df)

    def evaluate_predictions(self, y_true, y_pred):
        """
        翌月購買予測の評価一式
        """
        return {
            "roc_auc": PredictionMetrics.roc_auc(y_true, y_pred),
            "precision_at_10%": PredictionMetrics.precision_at_k(y_true, y_pred, k=0.1),
            "recall_at_10%": PredictionMetrics.recall_at_k(y_true, y_pred, k=0.1),
            "spearman_rank_corr": PredictionMetrics.spearman_rank_corr(y_true, y_pred)
        }

    def split_holdout(self, df, date_col="date", holdout_days=30):
        """
        時系列ホールドアウト
        """
        return HoldoutSplitter.split_by_time(df, date_col, holdout_days)
