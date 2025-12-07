# api/bq_client.py
from google.cloud import bigquery
import pandas as pd
from typing import List, Dict, Any
from .config import GCP_PROJECT
"""
BigQueryからDataframeを取得、結果を書き込むユーティリティ
Service Accountの権限で動作（Cloud Runのサービスアカウント）

"""
client = bigquery.Client(project=GCP_PROJECT)


def run_query_to_df(query: str) -> pd.DataFrame:
    """SQL を実行して pandas.DataFrame を返す"""
    job = client.query(query)
    df = job.to_dataframe()
    return df


def read_features_table(dataset: str, table: str, limit: int = None) -> pd.DataFrame:
    q = f"SELECT * FROM `{GCP_PROJECT}.{dataset}.{table}`"
    if limit:
        q += f" LIMIT {limit}"
    return run_query_to_df(q)


def read_orders_sample(dataset: str, table: str, limit: int = 10000) -> pd.DataFrame:
    q = f"SELECT * FROM `{GCP_PROJECT}.{dataset}.{table}` LIMIT {limit}"
    return run_query_to_df(q)


def upsert_rows(dataset: str, table: str, rows: List[Dict[str, Any]], write_disposition="WRITE_APPEND"):
    """シンプルに追加する。必要に応じて merge ロジックに置換"""
    table_ref = f"{GCP_PROJECT}.{dataset}.{table}"
    errors = client.insert_rows_json(table_ref, rows)
    if errors:
        raise RuntimeError(f"BigQuery insert errors: {errors}")
    return {"inserted": len(rows)}


def overwrite_table_from_df(dataset: str, table: str, df: pd.DataFrame, partition_field: str = None):
    """DataFrame を BigQuery にロード（overwrite）"""
    table_ref = f"{GCP_PROJECT}.{dataset}.{table}"
    job_config = bigquery.LoadJobConfig(write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE)
    if partition_field:
        job_config.time_partitioning = bigquery.TimePartitioning(field=partition_field)
    job = client.load_table_from_dataframe(df, table_ref, job_config=job_config)
    job.result()
    return {"rows": df.shape[0]}
