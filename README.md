# Credit Card Fraud Detection

> XGBoost fraud classifier trained on 284,807 real transactions · deployed as a REST API on Hugging Face Spaces · PR-AUC 0.88 · ROC-AUC 0.98

**Live API** → `https://sakshisingh2710-credit-card-fraud-detection.hf.space`
**Space page** → [huggingface.co/spaces/Sakshisingh2710/credit-card-fraud-detection](https://huggingface.co/spaces/Sakshisingh2710/credit-card-fraud-detection)

---

## What this project does

Detects fraudulent credit card transactions in real time. Given 30 transaction features (28 PCA-anonymised + Time + Amount), the model returns a fraud probability and a binary label in under 100 ms.

The dataset is the [MLG-ULB Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 European transactions from 2013, of which only 492 (0.17%) are fraud. The extreme class imbalance is the core technical challenge.

---

## Architecture

```
Client (curl / Postman / app)
        │
        │ HTTPS
        ▼
┌─────────────────────────────────────────┐
│   Hugging Face Spaces (Docker SDK)      │
│   credit-card-fraud-detection           │
│                                         │
│  ┌──────────────────────────────────┐   │
│  │  Gunicorn (2 workers × 2 threads)│   │
│  │  bound to 0.0.0.0:7860           │   │
│  │  ┌────────────────────────────┐  │   │
│  │  │  Flask 3.x REST API        │  │   │
│  │  │  ├── GET  /health          │  │   │
│  │  │  ├── GET  /info            │  │   │
│  │  │  ├── POST /predict         │  │   │
│  │  │  └── POST /predict/batch   │  │   │
│  │  └──────────────┬─────────────┘  │   │
│  └─────────────────│────────────────┘   │
│                    │ joblib.load        │
│  ┌─────────────────▼────────────────┐   │
│  │  model/                          │   │
│  │  ├── fraud_pipeline.joblib       │   │
│  │  │   ├─ ColumnTransformer        │   │
│  │  │   │  └─ StandardScaler        │   │
│  │  │   │     (Time + Amount only)  │   │
│  │  │   └─ XGBClassifier            │   │
│  │  └── metadata.json               │   │
│  └──────────────────────────────────┘   │
└─────────────────────────────────────────┘
```

The model artifact is a single sklearn `Pipeline` — preprocessing (StandardScaler on Time/Amount) and inference (XGBClassifier) are serialised as one unit. No separate scaler file, no manual transform step, no train/serve skew risk.

The API is built and run from a single `Dockerfile`. The live deployment runs on Hugging Face Spaces, which builds the image on push and routes external traffic to port `7860`.

---

## Tech stack

| Layer | Technology |
|---|---|
| Model | XGBoost 3.2 · scikit-learn 1.8 |
| Artifact | sklearn `Pipeline` (ColumnTransformer + XGBClassifier) — single `.joblib` |
| Imbalance handling | `scale_pos_weight=577` · SMOTE (CV only) |
| Explainability | SHAP TreeExplainer |
| API | Flask 3.1 · Gunicorn 23 |
| Containerisation | Docker (python:3.12-slim) |
| Hosting | Hugging Face Spaces (Docker SDK, free CPU tier) |
| Testing | pytest · 21 tests · Flask test client |

---

## Model performance

Evaluated on a held-out 20% test split (56,962 transactions, 98 fraud cases).

| Metric | Score |
|---|---|
| **PR-AUC** | **0.88** (5-fold CV on the training set: 0.85 ± 0.02) |
| ROC-AUC | 0.98 |
| Fraud recall | 82% (80 of 98 frauds caught) |
| Fraud precision | 88% (11 false alarms in 56,864 legitimate transactions) |
| Decision threshold | 0.86 |

Recall and precision are at the 0.86 threshold, which was chosen without touching the test set (see below). Reproduce with `python threshold_oof.py` (results in `results/threshold_oof.json`; scikit-learn 1.8, XGBoost 3.2).

**Why PR-AUC over ROC-AUC?**
With 0.17% fraud, a model that predicts "legitimate" for every transaction scores 99.8% accuracy and ROC-AUC ~0.5. PR-AUC is the right metric for severe class imbalance — it measures performance specifically on the positive (fraud) class.

**How the threshold was chosen (0.86)**
`scale_pos_weight=577` makes the model's probabilities run high, so the default 0.5 is not the obvious cut-off. The threshold maximises F1 on **out-of-fold predictions from 5-fold CV on the training set only**; the test set is scored once, at the end. An earlier version (v2.0.0) picked 0.99 by sweeping F1 on the test set itself, which made its test precision/recall (95% / 79%) optimistic. F1 is nearly flat between 0.5 and 0.99 for this model (0.85 throughout), so the threshold is really a business choice: 0.99 trades recall (77%) for fewer false alarms (4).

---

## Key ML decisions

**Single Pipeline artifact** — `StandardScaler` (fit on Time/Amount only) and `XGBClassifier` are wrapped in a sklearn `Pipeline` and serialised as one `fraud_pipeline.joblib`. Preprocessing and inference travel together — the scaler's fitted statistics cannot go out of sync with the model. This is v2 of the artifact; v1 saved scaler and model as separate files.

**Split before scaling** — The `ColumnTransformer` inside the Pipeline is fit only on training data, then applied to the test set via `pipeline.predict_proba()`. Fitting on the full dataset before splitting is data leakage.

**SMOTE inside CV folds only** — synthetic oversampling is applied within each training fold during cross-validation. Applying SMOTE before splitting introduces synthetic fraud samples into the validation set, inflating recall.

**`scale_pos_weight` on the final model** — XGBoost's built-in class weighting handles imbalance during full training without requiring SMOTE, keeping the feature distribution clean.

**SHAP for explainability** — `TreeExplainer` gives exact (not approximate) Shapley values for tree models. Top fraud predictors: V14, V17, V12, V10, V4.

---

## API reference

**Base URL:** `https://sakshisingh2710-credit-card-fraud-detection.hf.space`

### GET /health
Liveness probe. Returns 200 when the model is loaded and the server is ready.

```bash
curl https://sakshisingh2710-credit-card-fraud-detection.hf.space/health
```
```json
{"model_version": "2.0.0", "status": "ok"}
```

### GET /info
Model metadata — version, threshold, metrics, training parameters.

```bash
curl https://sakshisingh2710-credit-card-fraud-detection.hf.space/info
```
```json
{
  "model_version": "2.0.0",
  "artifact": "fraud_pipeline.joblib",
  "optimal_threshold": 0.86,
  "feature_count": 30,
  "test_pr_auc": 0.8787,
  "test_roc_auc": 0.9825,
  "scale_pos_weight": 577.29,
  "training_fraud_rate": 0.00173
}
```

### POST /predict
Single transaction prediction.

**Request body** — 30 floats in order: V1–V28 (PCA), Time (seconds), Amount (USD).

```bash
curl -X POST https://sakshisingh2710-credit-card-fraud-detection.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}'
```
```json
{
  "fraud_probability": 0.000163,
  "prediction": 0,
  "label": "LEGITIMATE",
  "threshold_used": 0.86,
  "model_version": "2.0.0"
}
```

**Validation errors return 400** with a descriptive message — wrong feature count, non-numeric values, missing key, invalid JSON.

### POST /predict/batch
Up to 1,000 transactions per request. Partial errors are collected per-index without failing the entire batch.

```bash
curl -X POST https://sakshisingh2710-credit-card-fraud-detection.hf.space/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {"features": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},
      {"features": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}
    ]
  }'
```
```json
{
  "results": [
    {"index": 0, "fraud_probability": 0.000163, "prediction": 0, "label": "LEGITIMATE"},
    {"index": 1, "fraud_probability": 0.000163, "prediction": 0, "label": "LEGITIMATE"}
  ],
  "total": 2,
  "processed": 2,
  "fraud_count": 0,
  "error_count": 0
}
```

---

## Run locally

**Prerequisites:** Python 3.12+, Docker Desktop

> **Note:** `model/` is not included in the GitHub repository (gitignored). To run locally, either retrain the model (below) or download `fraud_pipeline.joblib` and `metadata.json` from the [live Space](https://huggingface.co/spaces/Sakshisingh2710/credit-card-fraud-detection/tree/main/model) and place them in `model/`.

```bash
git clone https://github.com/sakshisingh-mooni/credit-card-fraud-detection
cd credit-card-fraud-detection

# Install API dependencies
pip install -r requirements.txt

# Generate test fixtures and run tests
python generate_fixtures.py
python -m pytest tests/ -v
# Expected: 21 passed

# Start the API (requires model/ — see note above)
python app.py
# or with gunicorn:
gunicorn --bind 0.0.0.0:7860 --workers 2 --threads 2 app:app

# Test it
curl http://localhost:7860/health
```

**To build and run the container locally:**
```bash
docker build -t fraud-api .
docker run -p 7860:7860 fraud-api
curl http://localhost:7860/health
```

**To retrain the model**, open `credit_card_fraud_detection_v2.ipynb`, add `creditcard.csv` to the project root, and run Kernel → Restart & Run All. The last cell builds the sklearn Pipeline, verifies output, and exports `fraud_pipeline.joblib` + `metadata.json` to `model/`.

Install notebook dependencies:
```bash
pip install -r requirements-notebook.txt
```

---

## Project structure

```
credit-card-fraud-detection/
├── README.md
├── app.py                          ← Flask REST API (loads fraud_pipeline.joblib)
├── Dockerfile                      ← python:3.12-slim, non-root user, port 7860
├── .dockerignore
├── .gitignore
├── requirements.txt                ← API runtime deps only
├── requirements-notebook.txt       ← training deps (pandas, shap, imbalanced-learn)
├── SAVE_MODEL_CELL.py              ← paste as last notebook cell to export pipeline
├── credit_card_fraud_detection_v2.ipynb
├── model/                          ← gitignored in GitHub; committed in HF Spaces repo
│   ├── fraud_pipeline.joblib       ← sklearn Pipeline (ColumnTransformer + XGBClassifier)
│   └── metadata.json               ← threshold, metrics, feature order
└── tests/
    ├── fixtures/                   ← generated locally via generate_fixtures.py (gitignored)
    ├── conftest.py                 ← sets MODEL_DIR before app import
    └── test_api.py                 ← 21 smoke tests
```

### Two-repo deployment pattern

This project uses two separate git repos to manage the model artifact cleanly:

| Repo | Contains `model/` | Purpose |
|---|---|---|
| `github.com/sakshisingh-mooni/credit-card-fraud-detection` | No (gitignored) | Source code, notebook, tests |
| HF Spaces repo | Yes (committed) | Live deployment — Dockerfile copies `model/` into image |

The `model/` directory is gitignored in the GitHub repo to avoid committing large binary files. The HF Spaces repo is a separate clone where `model/` is tracked and committed so the Dockerfile can copy it into the Docker image at build time.

---

## Deployment

The live API is deployed on **Hugging Face Spaces** (Docker SDK, free CPU tier). The Space repo mirrors this one but additionally commits `model/`, since the Dockerfile copies it into the image at build time.

Space: [huggingface.co/spaces/Sakshisingh2710/credit-card-fraud-detection](https://huggingface.co/spaces/Sakshisingh2710/credit-card-fraud-detection)

---

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — MLG-ULB, Université Libre de Bruxelles.
284,807 transactions · 492 fraud (0.17%) · 28 PCA-anonymised features + Time + Amount.
The CSV is not committed to this repository.

---

## License

MIT
