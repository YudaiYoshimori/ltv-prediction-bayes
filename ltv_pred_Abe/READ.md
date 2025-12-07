



# Cloud Run デプロイ手順（簡易）

## 前提
- GCP project がセットされている
- gcloud CLI ログイン済み
- Cloud Run API enabled
- Cloud Build API enabled
- Cloud Run 実行用サービスアカウントに BigQuery の read/write 権限があること

## 1. ビルド & デプロイ
gcloud builds submit --tag gcr.io/$GCP_PROJECT/cltv-api

gcloud run deploy cltv-api \
  --image gcr.io/$GCP_PROJECT/cltv-api \
  --region=asia-northeast1 \
  --platform=managed \
  --set-env-vars GCP_PROJECT=<your-project>,BQ_DATASET=<dataset>,FEATURES_TABLE=<features_table>,MODEL_PARAM_TABLE=<model_param_table>,PREDICTION_TABLE=<prediction_table> \
  --allow-unauthenticated  # 本番は適切に IAM 制御してください

## 2. 実行
curl -X GET https://<SERVICE_URL>/health

# Train
curl -X POST -H "Content-Type: application/json" \
  -d '{"limit":100, "parallel": true}' \
  https://<SERVICE_URL>/train

# Predict
curl -X POST -H "Content-Type: application/json" \
  -d '{}' \
  https://<SERVICE_URL>/predict
