"""
traffic/traffic.py
------------------
Simulates continuous prediction requests to the FastAPI server.
Sends real rows from fraudTrain.csv, then optionally injects garbage data
to trigger drift detection.

Usage:
  python traffic/traffic.py            # normal traffic
  python traffic/traffic.py --garbage  # inject garbage data
"""

import os
import argparse
import time
import random
import numpy as np
import pandas as pd
import requests
from datetime import datetime

API_URL      = "http://localhost:8000/predict"
DATA_PATH    = "dataset/fraudTrain.csv"
CURRENT_PATH = "data/current.csv"
DELAY        = 0.2   # seconds between requests (~5 req/sec)


def engineer_features(row):
    """Mirror the same feature engineering done in train.py."""
    trans_dt = pd.to_datetime(row["trans_date_trans_time"])
    dob_dt   = pd.to_datetime(row["dob"])

    distance = np.sqrt(
        (row["lat"] - row["merch_lat"]) ** 2 +
        (row["long"] - row["merch_long"]) ** 2
    )

    CATEGORIES = [
        "entertainment", "food_dining", "gas_transport", "grocery_net",
        "grocery_pos", "health_fitness", "home", "kids_pets",
        "misc_net", "misc_pos", "personal_care", "shopping_net",
        "shopping_pos", "travel",
    ]
    GENDERS = ["F", "M"]
    STATES  = [
        "AK","AL","AR","AZ","CA","CO","CT","DC","DE","FL","GA","HI",
        "IA","ID","IL","IN","KS","KY","LA","MA","MD","ME","MI","MN",
        "MO","MS","MT","NC","ND","NE","NH","NJ","NM","NV","NY","OH",
        "OK","OR","PA","RI","SC","SD","TN","TX","UT","VA","VT","WA",
        "WI","WV","WY",
    ]

    cat_enc    = CATEGORIES.index(row["category"]) if row["category"] in CATEGORIES else 0
    gender_enc = GENDERS.index(row["gender"])      if row["gender"]   in GENDERS    else 0
    state_enc  = STATES.index(row["state"])        if row["state"]    in STATES     else 0

    return {
        "amt":          float(row["amt"]),
        "hour":         int(trans_dt.hour),
        "dayofweek":    int(trans_dt.dayofweek),
        "month":        int(trans_dt.month),
        "age":          int((trans_dt - dob_dt).days // 365),
        "distance":     float(distance),
        "city_pop":     int(row["city_pop"]),
        "unix_time":    int(row["unix_time"]),
        "lat":          float(row["lat"]),
        "long":         float(row["long"]),
        "merch_lat":    float(row["merch_lat"]),
        "merch_long":   float(row["merch_long"]),
        "category_enc": cat_enc,
        "gender_enc":   gender_enc,
        "state_enc":    state_enc,
    }


def make_garbage_payload():
    """Returns intentionally corrupted data to trigger drift detection."""
    return {
        "amt":          float(np.random.uniform(500000, 9999999)),
        "hour":         random.randint(0, 23),
        "dayofweek":    random.randint(0, 6),
        "month":        random.randint(1, 12),
        "age":          random.randint(-50, 200),
        "distance":     float(np.random.uniform(5000, 99999)),
        "city_pop":     random.randint(-1000, 0),
        "unix_time":    random.randint(0, 9999999999),
        "lat":          float(np.random.uniform(-999, 999)),
        "long":         float(np.random.uniform(-999, 999)),
        "merch_lat":    float(np.random.uniform(-999, 999)),
        "merch_long":   float(np.random.uniform(-999, 999)),
        "category_enc": random.randint(99, 999),
        "gender_enc":   random.randint(99, 999),
        "state_enc":    random.randint(99, 999),
    }


def log_to_current(payload):
    """Append the payload to data/current.csv for drift monitoring."""
    os.makedirs("data", exist_ok=True)
    df = pd.DataFrame([payload])
    write_header = not os.path.exists(CURRENT_PATH)
    df.to_csv(CURRENT_PATH, mode="a", header=write_header, index=False)


def send_request(payload, label="NORMAL"):
    try:
        resp = requests.post(API_URL, json=payload, timeout=5)
        result = resp.json()
        ts = datetime.now().strftime("%H:%M:%S")
        print(
            f"[{ts}] Sent: {label:8s} | "
            f"Prediction: {result.get('label','?'):6s} | "
            f"Confidence: {result.get('confidence', 0):.4f} | "
            f"Latency: {result.get('latency_ms', 0):.1f}ms"
        )
        log_to_current(payload)
    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect to API. Is uvicorn running?")
        time.sleep(2)
    except Exception as e:
        print(f"ERROR: {e}")


def run_normal(df):
    print("Starting normal traffic simulation (~5 req/sec)...")
    print("Press Ctrl+C to stop.\n")
    while True:
        row = df.sample(1).iloc[0]
        payload = engineer_features(row)
        actual  = "FRAUD" if row["is_fraud"] == 1 else "NORMAL"
        send_request(payload, label=actual)
        time.sleep(DELAY)


def run_garbage():
    print("Injecting GARBAGE data to trigger drift detection...")
    print("Press Ctrl+C to stop.\n")
    while True:
        payload = make_garbage_payload()
        send_request(payload, label="GARBAGE")
        time.sleep(DELAY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--garbage", action="store_true",
        help="Inject garbage data instead of real data"
    )
    args = parser.parse_args()

    if args.garbage:
        run_garbage()
    else:
        print("Loading dataset...")
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded {len(df):,} rows.\n")
        run_normal(df)