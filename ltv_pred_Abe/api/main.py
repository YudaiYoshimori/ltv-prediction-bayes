# api/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import logging
import time

from api.config import GCP_PROJECT, BQ_DATASET, FEATURES_TABLE, MODEL_PARAM_TABLE, PREDICTION_TABLE
from api.bq_client import read_features_table, upsert_rows
from api.estimator_service import EstimatorService
"""
FastAPI アプリ、/train と /predict エンドポイントを提供
Cloud Composer からは HTTP リクエストで起動（Cloud Composer の SimpleHttpOperator など）
"""
app = FastAPI()
logger = logging.getLogger("uvicorn.info")
service = EstimatorService()


class TrainRequest(BaseModel):
    limit: Optional[int] = None
    parallel: Optional[bool] = True


class PredictRequest(BaseModel):
    # If provided, restrict to these user_ids (list)
    user_ids: Optional[list] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/train")
def train(req: TrainRequest):
    """
    1) Read FEATURES_TABLE from BigQuery
    2) Run MAP estimation for all rows (or limited rows)
    3) Insert parameter rows into MODEL_PARAM_TABLE
    """
    start = time.time()
    try:
        features_df = read_features_table(BQ_DATASET, FEATURES_TABLE, limit=req.limit)
        if features_df.empty:
            raise HTTPException(status_code=400, detail="No features data found")

        rows = service.train_batch_from_features_df(features_df, parallel=req.parallel)
        # Insert into model param table (you may prefer MERGE; here we append)
        from .bq_client import upsert_rows
        # target table for params
        target_table = MODEL_PARAM_TABLE
        upsert_rows(BQ_DATASET, target_table, rows)
        elapsed = time.time() - start
        return {"status": "ok", "processed": len(rows), "elapsed_sec": elapsed}
    except Exception as e:
        logger.exception("train failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
def predict(req: PredictRequest):
    """
    Use latest model params and compute metrics (if user_ids provided, filter).
    For simplicity this endpoint triggers training->predict in single pass if params not exist.
    """
    start = time.time()
    try:
        # Read latest model params (simple: read table, group by user_id take last)
        from .bq_client import run_query_to_df
        q = f"""
        SELECT * EXCEPT(row_num) FROM (
          SELECT *, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY trained_at DESC) AS row_num
          FROM `{GCP_PROJECT}.{BQ_DATASET}.{MODEL_PARAM_TABLE}`
        ) WHERE row_num = 1
        """
        params_df = run_query_to_df(q)
        if req.user_ids:
            params_df = params_df[params_df["user_id"].isin(req.user_ids)]

        # convert to list of dicts
        rows = params_df.to_dict(orient="records")
        # optionally compute prediction metrics already stored, but ensure output table updated
        # Reformat rows to match PREDICTION_TABLE schema
        # reuse EstimatorService.predict_and_store
        result = service.predict_and_store(rows, out_dataset=BQ_DATASET, out_table=PREDICTION_TABLE)
        elapsed = time.time() - start
        return {"status": "ok", "inserted": result["inserted"], "elapsed_sec": elapsed}
    except Exception as e:
        logger.exception("predict failed")
        raise HTTPException(status_code=500, detail=str(e))
