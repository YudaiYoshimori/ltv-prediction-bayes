# api/config.py
import os
"""
環境変数名・デフォルトをまとめる。

"""

# GCP / BigQuery
GCP_PROJECT = os.environ.get("GCP_PROJECT")  # 必須
BQ_DATASET = os.environ.get("BQ_DATASET", "marketing")  # デフォルトdataset名
ORDERS_TABLE = os.environ.get("ORDERS_TABLE", "orders")  # raw orders table
FEATURES_TABLE = os.environ.get("FEATURES_TABLE", "customer_features")  # 前処理済み特徴量テーブル
MODEL_PARAM_TABLE = os.environ.get("MODEL_PARAM_TABLE", "cltv_abe_params")  # 学習結果保存先
PREDICTION_TABLE = os.environ.get("PREDICTION_TABLE", "daily_cltv_scoring")  # 推論結果保存先

# その他
BATCH_PAGE_SIZE = int(os.environ.get("BATCH_PAGE_SIZE", "1000"))  # 一度に処理する顧客数
PARALLEL_WORKERS = int(os.environ.get("PARALLEL_WORKERS", "4"))  # 並列ワーカー数（必要なら）
