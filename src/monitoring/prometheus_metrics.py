"""
Metrik Prometheus untuk layanan model (model-serving dan api-service).

Ada dua kelompok metrik:
- Operasional: jumlah request, latensi HTTP, latensi inferensi. CPU dan RAM
  diambil dari process collector bawaan prometheus_client
  (process_cpu_seconds_total, process_resident_memory_bytes).
- Performa model / data drift: distribusi prediksi, perubahan harga yang
  diprediksi, rata-rata fitur input, dan jumlah input yang keluar dari
  rentang data training (lihat reference_stats.json).

Rata-rata fitur dan rata-rata perubahan prediksi disimpan sebagai gauge
"window mean" (rata-rata N observasi terakhir per replika). Counter/histogram
_sum tidak dipakai di sini karena nilainya bisa negatif (mis. return_1h),
sehingga rate() di Prometheus akan salah membaca penurunan sebagai reset.
"""

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

logger = logging.getLogger(__name__)

TRACKED_PATHS = {"/invocations", "/predict", "/ping", "/health", "/model-info", "/reload"}

# Fitur yang dipantau untuk drift (rata-rata dan out-of-range per fitur)
DRIFT_FEATURES = ["close", "volume", "return_1h", "rolling_std_6", "number_of_trades", "price_range"]

WINDOW_SIZE = int(os.getenv("METRICS_WINDOW_SIZE", "200"))

REFERENCE_STATS_PATH = Path(
    os.getenv("REFERENCE_STATS_PATH", Path(__file__).with_name("reference_stats.json"))
)

HTTP_REQUESTS = Counter(
    "model_http_requests_total",
    "Jumlah request HTTP ke layanan model",
    ["endpoint", "method", "status"],
)
HTTP_LATENCY = Histogram(
    "model_http_request_duration_seconds",
    "Latensi request HTTP end-to-end (detik)",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 2.5, 5),
)
INFERENCE_LATENCY = Histogram(
    "model_inference_duration_seconds",
    "Waktu eksekusi model.predict() saja (detik)",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)
PREDICTED_ROWS = Counter("model_predicted_rows_total", "Jumlah baris data yang diprediksi")
ROWS_OUT_OF_RANGE = Counter(
    "model_rows_out_of_range_total",
    "Jumlah baris yang punya minimal satu fitur di luar rentang data training",
)
PREDICTION = Histogram(
    "model_prediction_usdt",
    "Distribusi nilai prediksi harga close 1 jam berikutnya (USDT)",
    buckets=tuple(float(b) for b in range(60000, 100001, 1000)),
)
PREDICTED_CHANGE = Histogram(
    "model_predicted_change_ratio",
    "Perubahan harga yang diprediksi relatif terhadap harga close input (prediksi/close - 1)",
    buckets=(-0.15, -0.1, -0.075, -0.05, -0.03, -0.02, -0.01, -0.005, -0.0025, -0.001, 0,
             0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15),
)
PREDICTED_CHANGE_MEAN = Gauge(
    "model_predicted_change_window_mean",
    "Rata-rata (prediksi/close - 1) pada N prediksi terakhir",
)
INPUT_FEATURE_MEAN = Gauge(
    "model_input_feature_window_mean",
    "Rata-rata fitur input pada N observasi terakhir",
    ["feature"],
)
OUT_OF_RANGE = Counter(
    "model_input_out_of_range_total",
    "Jumlah nilai fitur input di luar rentang [min, max] data training",
    ["feature"],
)
LAST_PREDICTION = Gauge("model_last_prediction_usdt", "Nilai prediksi terakhir (USDT)")
MODEL_INFO = Gauge("model_info", "Model yang sedang dimuat", ["model_name", "alias", "version"])
REFERENCE_FEATURE = Gauge(
    "model_reference_feature",
    "Statistik fitur pada data training (acuan drift)",
    ["feature", "stat"],
)

# Supaya seri out-of-range sudah ada (nilai 0) sejak awal, bukan baru muncul saat drift
for _feature in DRIFT_FEATURES:
    OUT_OF_RANGE.labels(_feature)

_windows = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))
_windows_lock = threading.Lock()


def _push_window(key, values):
    """Tambah nilai ke jendela geser lalu kembalikan rata-ratanya."""
    with _windows_lock:
        window = _windows[key]
        window.extend(values)
        return float(np.mean(window)) if window else float("nan")


def _load_reference_stats():
    try:
        with open(REFERENCE_STATS_PATH, encoding="utf-8") as f:
            return json.load(f)["features"]
    except Exception as error:
        logger.warning("reference_stats.json tidak terbaca, deteksi out-of-range nonaktif: %s", error)
        return {}


REFERENCE_STATS = _load_reference_stats()

for _feature in DRIFT_FEATURES:
    for _stat, _value in REFERENCE_STATS.get(_feature, {}).items():
        REFERENCE_FEATURE.labels(_feature, _stat).set(_value)


def record_prediction(features, predictions):
    """Catat statistik input dan output model. Error di sini tidak boleh menggagalkan prediksi."""
    try:
        df = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
        preds = np.asarray(predictions, dtype=float).ravel()
        if preds.size == 0:
            return

        PREDICTED_ROWS.inc(preds.size)
        LAST_PREDICTION.set(preds[-1])
        for value in preds:
            PREDICTION.observe(value)

        if "close" in df.columns:
            close = df["close"].astype(float).to_numpy()
            valid = close > 0
            changes = preds[valid] / close[valid] - 1
            for change in changes:
                PREDICTED_CHANGE.observe(change)
            if changes.size:
                PREDICTED_CHANGE_MEAN.set(_push_window("__predicted_change__", changes))

        for feature in DRIFT_FEATURES:
            if feature in df.columns:
                values = df[feature].astype(float).to_numpy()
                INPUT_FEATURE_MEAN.labels(feature).set(_push_window(feature, values))

        any_out = np.zeros(len(df), dtype=bool)
        for feature, stats in REFERENCE_STATS.items():
            if feature not in df.columns:
                continue
            values = df[feature].astype(float).to_numpy()
            out = (values < stats["min"]) | (values > stats["max"])
            any_out |= out
            if feature in DRIFT_FEATURES:
                OUT_OF_RANGE.labels(feature).inc(int(out.sum()))
        ROWS_OUT_OF_RANGE.inc(int(any_out.sum()))
    except Exception:
        logger.exception("Gagal mencatat metrik prediksi")


def instrument_app(app: FastAPI):
    """Tambahkan middleware pencatat request dan endpoint /metrics ke aplikasi FastAPI."""

    @app.middleware("http")
    async def prometheus_middleware(request: Request, call_next):
        path = request.url.path
        if path == "/metrics":
            return await call_next(request)

        endpoint = path if path in TRACKED_PATHS else "other"
        start = time.perf_counter()
        status = "500"
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            HTTP_LATENCY.labels(endpoint).observe(time.perf_counter() - start)
            HTTP_REQUESTS.labels(endpoint, request.method, status).inc()

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
