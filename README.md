# 🛡️ Real-Time Fraud Detection & MLOps Monitoring System

A production-style ML monitoring pipeline that detects credit card fraud in real time, tracks model performance, and visualizes system health through a live Grafana dashboard.

## 🏗️ Architecture

```
fraudTrain.csv
     │
     ▼
┌─────────────┐     POST /predict      ┌──────────────────┐
│ traffic.py  │ ──────────────────────▶│   FastAPI app    │
│ (simulator) │                        │   (app.py)       │
└─────────────┘                        └────────┬─────────┘
     │                                          │
     │ logs to                         exposes  │
     ▼                                          ▼
data/current.csv                    /metrics (port 8000)
     │                                          │
     ▼                                          ▼
┌─────────────┐                      ┌──────────────────┐
│  drift.py   │                      │   Prometheus     │
│ (Evidently) │ ──────────────────▶  │   (port 9090)    │
└─────────────┘  drift metrics       └────────┬─────────┘
                 (port 8001)                  │
                                              ▼
                                    ┌──────────────────┐
                                    │     Grafana      │
                                    │   (port 3000)    │
                                    └──────────────────┘
```

---



## 🧰 Tech Stack


| Component        | Technology                  |
| ---------------- | --------------------------- |
| Model            | XGBoost                     |
| API              | FastAPI + Uvicorn           |
| Metrics          | Prometheus                  |
| Visualization    | Grafana                     |
| Drift Detection  | Evidently AI                |
| Containerization | Docker Compose              |
| Dataset          | Simulated Credit Card Fraud |


---



## 📁 Project Structure

```
CC_Fraud_Detection/
├── app.py                          # FastAPI prediction server
├── Dockerfile                      # Container definition for FastAPI
├── requirements.txt
├── dataset/
│   ├── fraudTrain.csv              # Training data
│   └── fraudTest.csv               # Test data
├── model/
│   └── fraud_model.pkl             # Trained XGBoost model
├── training/
│   └── train.py                    # Model training script
├── traffic/
│   └── traffic.py                  # Traffic simulator
├── monitoring/
│   └── drift.py                    # Evidently drift monitor
├── data/
│   ├── reference.csv               # Reference data for drift detection
│   └── current.csv                 # Rolling window of predictions
└── docker/
    ├── docker-compose.yml
    ├── prometheus.yml
    └── grafana/
        ├── provisioning/
        │   └── datasources/
        │       └── prometheus.yml
        └── dashboards/
            └── fraud_dashboard.json
```

---



## 🚀 Quick Start



### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/CC_Fraud_Detection.git
cd CC_Fraud_Detection
```



### 2. Add the dataset

Download the dataset and place the files in the `dataset/` folder:

- `dataset/fraudTrain.csv`
- `dataset/fraudTest.csv`



### 3. Train the model

```bash
pip install -r requirements.txt
python training/train.py
```

This produces `model/fraud_model.pkl` and `data/reference.csv`.

### 4. Start the full stack

```bash
cd docker
docker compose up --build
```


| Service    | URL                                                      |
| ---------- | -------------------------------------------------------- |
| FastAPI    | [http://localhost:8000/docs](http://localhost:8000/docs) |
| Prometheus | [http://localhost:9090](http://localhost:9090)           |
| Grafana    | [http://localhost:3000](http://localhost:3000)           |


Grafana login: `admin` / `admin`

### 5. Run the traffic simulator

```bash
# Normal traffic
python traffic/traffic.py

# Inject garbage data to trigger drift detection
python traffic/traffic.py --garbage
```



### 6. Run drift monitoring

```bash
python monitoring/drift.py
```

Drift reports are saved to `data/drift_reports/` as HTML files.

---



## 📊 Grafana Dashboard

Import `docker/grafana/dashboards/fraud_dashboard.json` into Grafana to get:


| Panel                     | Description                           |
| ------------------------- | ------------------------------------- |
| Total Prediction Requests | Running count of all predictions      |
| Total Fraud Predictions   | Running fraud count                   |
| Fraud Rate %              | Turns orange >5%, red >15%            |
| Latest Confidence Score   | Model certainty on last prediction    |
| Prediction Request Rate   | Live requests/sec and fraud/sec       |
| Latency p50/p95/p99       | Response time percentiles             |
| Confidence Distribution   | Confidence trends over time           |
| Data Drift Score          | Spikes when input distribution shifts |
| Drifted Features Count    | Number of features currently drifting |
| Drift Detected            | NO DRIFT / DRIFT DETECTED indicator   |


---



## 🧪 Demo: Drift Injection

To demonstrate drift detection, stop the normal traffic simulator and run:

```bash
python traffic/traffic.py --garbage
```

This sends corrupted inputs with:

- `amt` in the millions (normal range: $0–$2,000)
- Impossible coordinates (lat/long outside valid range)
- Negative city population
- Invalid category/gender/state encodings

Within 60 seconds, `drift.py` will detect the distribution shift and update the Grafana drift panels.

---



## 🏋️ Model Performance

Trained on simulated credit card transaction data with ~0.58% fraud rate.


| Metric            | Score  |
| ----------------- | ------ |
| ROC-AUC           | ~0.98  |
| Average Precision | ~0.85+ |


Class imbalance handled via `scale_pos_weight` in XGBoost.

---



## 🔧 Features Engineered


| Feature                                   | Source                                                         |
| ----------------------------------------- | -------------------------------------------------------------- |
| `hour`, `dayofweek`, `month`              | Extracted from transaction timestamp                           |
| `age`                                     | Calculated from date of birth                                  |
| `distance`                                | Euclidean distance between cardholder and merchant coordinates |
| `category_enc`, `gender_enc`, `state_enc` | Label-encoded categorical fields                               |


---



## 📦 Requirements

```
fastapi
uvicorn
joblib
numpy
pandas
scikit-learn
xgboost
prometheus-client
evidently
requests
```

Install with:

```bash
pip install -r requirements.txt
```

---



## 👤 Author

**Chiu Chang Ze**  