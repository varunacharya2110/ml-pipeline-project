# Churn Prediction — End-to-End ML Pipeline

A production-style ML system: data ingestion → feature engineering → model
training with experiment tracking → versioned model artifacts → REST API
serving → drift monitoring. Not a notebook — a system.

## Why this project (for your resume / interviews)

Most ML resume projects stop at "trained a model, got 85% accuracy" in a
notebook. This project demonstrates the parts that actually matter in
production, and that interviewers at strong companies probe for:

| Concern | Where it's handled |
|---|---|
| Data validation / schema drift | `src/data_ingestion.py` |
| Train/serve feature skew prevention | `src/feature_engineering.py` (fit once, save, reuse) |
| Experiment tracking & reproducibility | `src/train.py` (MLflow, with local fallback) |
| Model promotion gating | `src/train.py` (`MIN_ACCEPTABLE_F1` threshold) |
| Model versioning | `models/<run_id>/` + `model_production.joblib` pointer |
| Request validation at the API boundary | `api/main.py` (Pydantic) |
| Data drift detection in production | `monitoring/drift_check.py` (PSI metric) |
| Automated tests | `tests/test_api.py` |
| Containerization | `Dockerfile`, `docker-compose.yml` |

## Architecture

```
┌─────────────┐    ┌──────────────────┐    ┌───────────────┐
│ Raw Data    │───▶│ Feature Engineer  │───▶│ Train + Track │
│ (ingestion) │    │ (fit/save/reuse)  │    │ (MLflow gate) │
└─────────────┘    └──────────────────┘    └───────┬───────┘
                                                     ▼
┌─────────────┐    ┌──────────────────┐    ┌───────────────┐
│ Drift Report│◀───│ Prediction Log    │◀───│ FastAPI       │
│ (PSI check) │    │ (jsonl, per call) │    │ /predict      │
└─────────────┘    └──────────────────┘    └───────────────┘
```

## Project structure

```
ml-pipeline-project/
├── data/
│   ├── generate_data.py       # synthetic dataset (swap for real source)
│   └── raw_churn_data.csv     # generated on first run
├── src/
│   ├── data_ingestion.py      # load + validate schema/nulls
│   ├── feature_engineering.py # ColumnTransformer, save/load
│   └── train.py                # train, track, gate, version, promote
├── api/
│   └── main.py                 # FastAPI serving + prediction logging
├── monitoring/
│   └── drift_check.py          # PSI-based drift report
├── tests/
│   └── test_api.py
├── models/                     # generated: versioned runs + production pointer
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Step-by-step: run it locally

### 1. Set up the environment
```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate the dataset
```bash
python data/generate_data.py
```
This creates `data/raw_churn_data.csv` (5000 synthetic customers). In a real
job, you'd point `data_ingestion.py` at a database or S3 bucket instead —
that's the only file that would need to change.

### 3. Train the model
```bash
cd src && python train.py && cd ..
```
This will:
- Load and validate the data
- Split train/test (stratified, no leakage)
- Fit the preprocessor on train only
- Train a `RandomForestClassifier`
- Log the run (MLflow if installed, else `models/run_history.jsonl`)
- Gate: only promote if F1 ≥ 0.60
- Save a versioned copy to `models/<run_id>/` and update the
  `model_production.joblib` pointer

**View experiments in MLflow UI** (optional, needs `pip install mlflow`):
```bash
mlflow ui   # then open http://localhost:5000
```

### 4. Serve the model
```bash
uvicorn api.main:app --reload --port 8000
```
Open `http://localhost:8000` for the **Churn Radar dashboard** — a live UI
to run assessments, watch the risk gauge, see recent predictions, and
trigger a drift check.

Open `http://localhost:8000/docs` for interactive Swagger docs (auto-generated
API reference — useful for testing endpoints directly).

Try a prediction:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 3,
    "monthly_charges": 95.0,
    "contract_type": "month-to-month",
    "support_calls": 6,
    "tech_support": 0,
    "payment_delay_days": 12.0
  }'
```

Check what model version is live:
```bash
curl http://localhost:8000/metadata
```

### 5. Run tests
```bash
pytest tests/ -v
```

### 6. Check for data drift
After the API has served some real traffic (each call appends to
`models/prediction_log.jsonl`):
```bash
python monitoring/drift_check.py
```
This compares the live input distribution against the training
distribution using PSI (Population Stability Index) and flags features
that have drifted — the signal you'd use to trigger a retrain.

### 7. Run everything in Docker
```bash
docker-compose up --build
```
This starts the API (port 8000) and an MLflow tracking server (port 5000).

## What to say about this project in an interview

Be ready to explain, not just recite:
- **Why split before feature engineering?** To prevent data leakage — the
  scaler/encoder must never see test data statistics.
- **Why save the preprocessor alongside the model?** Training/serving skew:
  if the API recomputed scaling on live data instead of reusing the fitted
  transformer, predictions would silently be wrong.
- **Why a promotion gate?** Automated training shouldn't automatically
  deploy — a regressed model should stay in `models/<run_id>/` for review,
  never overwrite `model_production.joblib`.
- **Why PSI for drift instead of just watching accuracy?** In production
  you often don't have ground-truth labels in real time (a customer's
  actual churn outcome might not be known for months) — PSI only needs the
  *input* distribution, so it works when labels are delayed or missing.

## Natural extensions (mention these even if you don't build them — shows you know the roadmap)
- Swap RandomForest for XGBoost/LightGBM and compare via MLflow
- Add a scheduled retraining job (Airflow / cron) triggered by drift alerts
- Add authentication (API key) to the `/predict` endpoint
- Deploy to a cloud service (AWS ECS/Fargate, GCP Cloud Run) with CI/CD
- Add a Grafana dashboard reading from the prediction log
