"""
Simulasi beban kerja ke MLflow Model Serving (3 replika).

Setiap request me-resolve ulang nama service `model-serving` lewat DNS Docker,
lalu memilih salah satu IP replika secara acak (load balancing berbasis DNS).
Hasilnya terlihat di Grafana sebagai distribusi trafik per replika.

Data diambil dari baris dataset fitur (dengan sedikit noise). Untuk simulasi
data drift, harga bisa digeser dengan DRIFT_FACTOR (mis. 1.10 = harga naik 10%)
dan volume dengan VOLUME_FACTOR.

Contoh:
    docker compose run --rm load-generator
    docker compose run --rm -e DRIFT_FACTOR=1.10 -e DURATION_SECONDS=180 load-generator
"""

import collections
import json
import os
import random
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

TARGET_HOST = os.getenv("TARGET_HOST", "model-serving")
TARGET_PORT = int(os.getenv("TARGET_PORT", "8080"))
TARGET_PATH = os.getenv("TARGET_PATH", "/invocations")
DATA_PATH = os.getenv("DATA_PATH", "data/processed/btc_usdt_1h_features.csv")
RPS = float(os.getenv("RPS", "10"))
DURATION_SECONDS = int(os.getenv("DURATION_SECONDS", "300"))
DRIFT_FACTOR = float(os.getenv("DRIFT_FACTOR", "1.0"))
VOLUME_FACTOR = float(os.getenv("VOLUME_FACTOR", "1.0"))
NOISE = float(os.getenv("NOISE", "0.001"))
WORKERS = int(os.getenv("WORKERS", "8"))

FEATURE_COLUMNS = [
    "open", "high", "low", "close", "volume", "quote_asset_volume", "number_of_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume", "return_1h", "lag_close_1",
    "lag_close_3", "lag_close_6", "lag_close_24", "rolling_mean_6", "rolling_std_6",
    "price_range", "volume_change",
]
PRICE_COLUMNS = [
    "open", "high", "low", "close", "lag_close_1", "lag_close_3", "lag_close_6",
    "lag_close_24", "rolling_mean_6", "rolling_std_6", "price_range",
]
VOLUME_COLUMNS = ["volume", "taker_buy_base_volume", "number_of_trades"]
QUOTE_COLUMNS = ["quote_asset_volume", "taker_buy_quote_volume"]  # harga x volume

stats = collections.Counter()
lock = threading.Lock()


def build_row(df):
    row = df.sample(1).iloc[0].copy()
    noise = 1 + random.uniform(-NOISE, NOISE)
    for col in PRICE_COLUMNS:
        row[col] *= DRIFT_FACTOR * noise
    for col in VOLUME_COLUMNS:
        row[col] *= VOLUME_FACTOR
    for col in QUOTE_COLUMNS:
        row[col] *= DRIFT_FACTOR * VOLUME_FACTOR * noise
    return [float(row[col]) for col in FEATURE_COLUMNS]


def resolve_replicas():
    infos = socket.getaddrinfo(TARGET_HOST, TARGET_PORT, socket.AF_INET, socket.SOCK_STREAM)
    return sorted({info[4][0] for info in infos})


def send(df):
    try:
        ip = random.choice(resolve_replicas())
    except socket.gaierror as error:
        with lock:
            stats["dns_error"] += 1
        print(f"DNS gagal untuk {TARGET_HOST}: {error}")
        return

    payload = json.dumps(
        {"dataframe_split": {"columns": FEATURE_COLUMNS, "data": [build_row(df)]}}
    ).encode()
    request = urllib.request.Request(
        f"http://{ip}:{TARGET_PORT}{TARGET_PATH}",
        data=payload,
        headers={"Content-Type": "application/json", "Connection": "close"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
            ok = response.status == 200
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        ok = False

    with lock:
        stats[ip if ok else f"{ip} (gagal)"] += 1


def print_summary(elapsed):
    with lock:
        total = sum(stats.values())
        parts = ", ".join(f"{k}: {v}" for k, v in sorted(stats.items()))
    print(f"[{elapsed:5.0f}s] total {total} request | {parts}", flush=True)


def main():
    df = pd.read_csv(DATA_PATH)
    print(
        f"Target http://{TARGET_HOST}:{TARGET_PORT}{TARGET_PATH} | replika terdeteksi: {resolve_replicas()}\n"
        f"RPS={RPS}, durasi={DURATION_SECONDS}s, DRIFT_FACTOR={DRIFT_FACTOR}, VOLUME_FACTOR={VOLUME_FACTOR}",
        flush=True,
    )

    interval = 1 / RPS
    start = time.monotonic()
    next_report = start + 10
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        tick = start
        while time.monotonic() - start < DURATION_SECONDS:
            pool.submit(send, df)
            tick += interval
            time.sleep(max(0, tick - time.monotonic()))
            if time.monotonic() >= next_report:
                print_summary(time.monotonic() - start)
                next_report += 10

    print_summary(time.monotonic() - start)
    print("Simulasi selesai.")


if __name__ == "__main__":
    main()
