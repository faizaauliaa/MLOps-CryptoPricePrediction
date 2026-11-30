"""
Membuat reference_stats.json dari data training (80% awal, urutan waktu).

Statistik ini jadi acuan deteksi drift: input yang nilainya di luar [min, max]
data training dihitung sebagai out-of-range oleh layanan model.

Jalankan dari root repo:
    python src/monitoring/build_reference_stats.py
"""

import json
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/processed/btc_usdt_1h_features.csv")
OUTPUT_PATH = Path(__file__).with_name("reference_stats.json")

FEATURE_COLUMNS = [
    "open", "high", "low", "close", "volume", "quote_asset_volume", "number_of_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume", "return_1h", "lag_close_1",
    "lag_close_3", "lag_close_6", "lag_close_24", "rolling_mean_6", "rolling_std_6",
    "price_range", "volume_change",
]


def main():
    df = pd.read_csv(DATA_PATH)
    train = df.iloc[: int(len(df) * 0.8)]

    stats = {
        col: {
            "min": float(train[col].min()),
            "max": float(train[col].max()),
            "mean": float(train[col].mean()),
            "std": float(train[col].std()),
        }
        for col in FEATURE_COLUMNS
    }
    payload = {
        "source": str(DATA_PATH),
        "rows": len(train),
        "period": [str(train["open_time"].iloc[0]), str(train["open_time"].iloc[-1])],
        "features": stats,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Statistik {len(stats)} fitur dari {len(train)} baris training disimpan ke {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
