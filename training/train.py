"""
training/train.py
-----------------
Trains a fraud detection model on the simulated Credit Card Fraud dataset.
Saves:
  - model/fraud_model.pkl   (trained XGBoost model)
  - data/reference.csv      (training split, used later by Evidently)

Usage:
  python training/train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# ── Paths ──────────────────────────────────────────────────────────────────────
TRAIN_PATH = os.path.join("dataset", "fraudTrain.csv")
TEST_PATH  = os.path.join("dataset", "fraudTest.csv")
MODEL_DIR  = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.pkl")
REF_PATH   = os.path.join("data", "reference.csv")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)

# ── 1. Load data ───────────────────────────────────────────────────────────────
print("Loading dataset...")
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

print(f"  Train shape: {train_df.shape}")
print(f"  Test shape:  {test_df.shape}")
print(f"  Fraud rate (train): {train_df['is_fraud'].mean():.4%}")

# ── 2. Feature engineering ─────────────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()

    # DateTime features from transaction timestamp
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["hour"]      = df["trans_date_trans_time"].dt.hour
    df["dayofweek"] = df["trans_date_trans_time"].dt.dayofweek
    df["month"]     = df["trans_date_trans_time"].dt.month

    # Age from date of birth
    df["dob"] = pd.to_datetime(df["dob"])
    df["age"] = (df["trans_date_trans_time"] - df["dob"]).dt.days // 365

    # Distance between cardholder and merchant
    df["distance"] = np.sqrt(
        (df["lat"] - df["merch_lat"]) ** 2 +
        (df["long"] - df["merch_long"]) ** 2
    )

    # Encode categoricals
    for col in ["category", "gender", "state"]:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))

    return df

print("\nEngineering features...")
train_df = engineer_features(train_df)
test_df  = engineer_features(test_df)

FEATURE_COLS = [
    "amt",
    "hour", "dayofweek", "month",
    "age",
    "distance",
    "city_pop",
    "unix_time",
    "lat", "long", "merch_lat", "merch_long",
    "category_enc", "gender_enc", "state_enc",
]

TARGET_COL = "is_fraud"

X_train = train_df[FEATURE_COLS]
y_train = train_df[TARGET_COL]

X_test = test_df[FEATURE_COLS]
y_test = test_df[TARGET_COL]

print(f"  Features: {FEATURE_COLS}")

# ── 3. Handle class imbalance ──────────────────────────────────────────────────
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos
print(f"\n  scale_pos_weight: {scale_pos_weight:.1f}  (neg={neg:,}, pos={pos:,})")

# ── 4. Train XGBoost ───────────────────────────────────────────────────────────
print("\nTraining XGBoost...")
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50,
)

# ── 5. Evaluate ────────────────────────────────────────────────────────────────
print("\nEvaluating on test set...")
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal", "Fraud"]))
print(f"ROC-AUC:           {roc_auc_score(y_test, y_prob):.4f}")
print(f"Average Precision: {average_precision_score(y_test, y_prob):.4f}")

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"Confusion Matrix:  TP={tp}  FP={fp}  FN={fn}  TN={tn}")

# ── 6. Save model ──────────────────────────────────────────────────────────────
joblib.dump(model, MODEL_PATH)
print(f"\nModel saved → {MODEL_PATH}")

# ── 7. Save reference data (for Evidently drift monitoring) ───────────────────
reference_df = X_train.copy()
reference_df["amt_original"] = train_df.loc[X_train.index, "amt"]
reference_df["is_fraud"]     = y_train
reference_df.to_csv(REF_PATH, index=False)
print(f"Reference data saved → {REF_PATH}  ({len(reference_df):,} rows)")

print("\nDone. Next step: run app.py with uvicorn.")