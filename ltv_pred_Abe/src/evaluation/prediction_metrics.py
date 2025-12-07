import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from scipy.stats import spearmanr

class PredictionMetrics:
    """
    実データの翌月購買予測の評価を行う
    指標：ROC-AUC, Precision@k, Recall, 順位相関
    """

    @staticmethod
    def roc_auc(y_true, y_pred):
        return roc_auc_score(y_true, y_pred)

    @staticmethod
    def precision_at_k(y_true, y_score, k=0.1):
        """
        上位k%に対してPrecisionを算出
        """
        n_top = int(len(y_score) * k)
        idx = np.argsort(y_score)[::-1][:n_top]
        return precision_score(y_true[idx], np.ones(n_top))

    @staticmethod
    def recall_at_k(y_true, y_score, k=0.1):
        n_top = int(len(y_score) * k)
        idx = np.argsort(y_score)[::-1][:n_top]
        return recall_score(y_true[idx], np.ones(n_top))

    @staticmethod
    def spearman_rank_corr(y_true, y_pred):
        """
        CLTVのようなランキング指標の順位相関評価に利用
        """
        rho, _ = spearmanr(y_true, y_pred)
        return rho
