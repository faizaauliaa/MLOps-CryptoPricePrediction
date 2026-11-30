"""
MLflow Model Serving (LK-10) yang dilengkapi endpoint /metrics untuk Prometheus.

Server tetap memakai scoring server bawaan MLflow (mlflow.pyfunc.scoring_server),
jadi endpoint dan format request sama dengan `mlflow models serve`:
    GET  /ping, /health, /version
    POST /invocations   (dataframe_split, dataframe_records, dll.)
Tambahannya hanya GET /metrics dan pencatatan metrik di setiap prediksi.

Bedanya dengan image hasil `mlflow models build-docker`: model tidak dibundel
di image, tapi ditarik dari Model Registry (alias production) saat start.

Jalankan dari root repo:  python -m src.serving.serve
"""

import logging
import os
import socket
import time

import mlflow
import uvicorn
from mlflow import MlflowClient
from mlflow.pyfunc import scoring_server

from src.monitoring.prometheus_metrics import (
    INFERENCE_LATENCY,
    MODEL_INFO,
    instrument_app,
    record_prediction,
)

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "BTCUSDT-LightGBM-Best")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
HOST = os.getenv("SERVING_HOST", "0.0.0.0")
PORT = int(os.getenv("SERVING_PORT", "8080"))
LOAD_RETRIES = int(os.getenv("MODEL_LOAD_RETRIES", "30"))
LOAD_DELAY = int(os.getenv("MODEL_LOAD_DELAY", "5"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("model-serving")


def load_model():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

    for attempt in range(1, LOAD_RETRIES + 1):
        try:
            version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
            model = mlflow.pyfunc.load_model(model_uri)
            MODEL_INFO.labels(MODEL_NAME, MODEL_ALIAS, str(version.version)).set(1)
            logger.info("Model %s versi %s dimuat dari %s", model_uri, version.version, TRACKING_URI)
            return model
        except Exception as error:
            logger.warning("[%d/%d] Gagal memuat model: %s", attempt, LOAD_RETRIES, error)
            time.sleep(LOAD_DELAY)

    raise SystemExit(f"Model {model_uri} tidak bisa dimuat dari {TRACKING_URI}")


def add_prediction_metrics(model):
    """Bungkus model.predict supaya setiap prediksi tercatat ke Prometheus."""
    original_predict = model.predict

    def predict(data, params=None):
        start = time.perf_counter()
        result = original_predict(data, params=params)
        INFERENCE_LATENCY.observe(time.perf_counter() - start)
        record_prediction(data, result)
        return result

    model.predict = predict
    return model


def main():
    model = add_prediction_metrics(load_model())
    app = scoring_server.init(model)
    instrument_app(app)

    logger.info("Replika %s melayani model di http://%s:%d", socket.gethostname(), HOST, PORT)
    uvicorn.run(app, host=HOST, port=PORT, access_log=False)


if __name__ == "__main__":
    main()
