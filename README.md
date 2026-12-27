# Heart Disease Prediction System

An end-to-end, open-source cardiovascular risk screening platform built in Python. Rather than artificially merging incompatible medical datasets, the system trains and serves **two independent, cohort-pure ML pipelines** behind a shared inference engine (`src/inference.py`), a **FastAPI** REST service, and a plain-language **Streamlit** UI:

- **Basic Home Check (68,568 clean records — Kaggle Cardiovascular Disease cohort):** 11 everyday home-accessible inputs plus in-pipeline engineered **BMI** and **Pulse Pressure** (`ap_hi - ap_lo`).
- **Full Clinical Report (920 records — multi-site UCI Heart Disease cohort):** 13 hospital-grade inputs including resting ECG, stress-test ST depression, and fluoroscopy vessels.

Both models are selected strictly on out-of-fold **Recall** (minimizing False Negatives), audited with **evidence-gated Platt Scaling**, **bootstrap 95% confidence intervals**, and **demographic subgroup fairness audits**, and served with exact native **XGBoost TreeSHAP** explanations, **Out-of-Distribution (OOD) guardrails**, observational **What-If sensitivity**, **SQLAlchemy** logging (PostgreSQL with SQLite fallback), and an automated **`pytest`** suite.

> **Medical Disclaimer:** This project is strictly for **educational and demonstration purposes**. Trained on historical public datasets, it is **not** a medical device or clinical diagnostic tool and does not replace professional medical advice, diagnosis, or treatment.

---

## Key Engineering Highlights

- **Cohort-Pure Dual-Tier Architecture:** Avoids cross-dataset leakage and target-definition corruption by keeping the 70,000-row Cardiovascular cohort and 920-row UCI cohort completely separate—solving both the small-dataset ceiling and the everyday-user input mismatch.
- **Stateless Real-World Data Cleaning:** Removes **1,432 corrupt rows** from `cardio_train.csv` prior to splitting (**24 exact duplicates**, **1,330 invalid/inverted blood pressure readings**, and **78 anthropometric outliers**; `97.95%` retention), converts `age` from days to years, normalizes `gender` (`1/2`) to canonical `sex` (`0/1`), and turns impossible UCI `chol`/`trestbps` zeros into `NaN` for training-fold median imputation.
- **Zero Data Leakage & Train-Serve Parity:** Every statistical step (`CardioFeatureEngineer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`) is encapsulated inside `scikit-learn` `Pipeline` objects fit strictly inside 5-fold Stratified CV. Both Streamlit (`app.py`) and FastAPI (`src/api.py`) call the same `src/inference.py` module.
- **Evidence-Gated Calibration & Statistical Audits:** Tests Platt Scaling (`CalibratedClassifierCV`) strictly on out-of-fold CV Brier Score—adopting it on the Basic cohort (`0.1809 → 0.1808`) and keeping raw probabilities on Full UCI (`0.1382` vs. `0.1390`)—and reports non-parametric **bootstrap 95% CIs** plus **sex/age subgroup Recall & FN audits**.
- **Unified Native TreeSHAP & Guardrails:** XGBoost won both cohorts, providing consistent exact **TreeSHAP (`pred_contribs=True`)** log-odds drivers in both modes alongside `p01`–`p99` training-distribution OOD warnings and observational What-If scenarios.

---

## Model Benchmarks & Audits

### 1. Deployed Cohort Summary (Held-Out Test Sets)

| Screening Tier | Cohort (Clean / Test N) | Selected Model | Platt Calibration | Recall @ 0.50 (95% CI) | FN @ 0.50 | Recall @ 0.30 (95% CI) | FN @ 0.30 | ROC-AUC (95% CI) | Brier |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Basic Home** | Cardio 70k (`68,568` / `13,714`) | **XGBoost** | **Yes (Adopted)** | `0.7025` `[0.692, 0.715]` | 2,019 | **`0.8808`** `[0.874, 0.889]` | 809 | `0.8056` `[0.799, 0.813]` | `0.1785` |
| **Full Clinical** | UCI (`920` / `184`) | **XGBoost** | No (Raw verified) | **`0.9118`** `[0.856, 0.962]` | 9 | **`0.9706`** `[0.935, 1.000]` | 3 | **`0.9112`** `[0.869, 0.949]` | `0.1193` |

### 2. Out-of-Fold 5-Fold Stratified CV Comparison (Training Splits)

| Tier | Model | CV ROC-AUC | OOF Recall @ 0.50 | OOF Precision @ 0.50 | OOF FN @ 0.50 | OOF Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Basic (n = 54,854)** | **XGBoost (Selected)** | **0.8004** | **0.6928** | 0.7491 | **8,339** | **0.1809** |
| Basic (n = 54,854) | Random Forest | 0.7994 | 0.6791 | **0.7544** | 8,711 | 0.1815 |
| Basic (n = 54,854) | Logistic Regression | 0.7902 | 0.6653 | 0.7530 | 9,084 | 0.1875 |
| **Full (n = 736)** | **XGBoost (Selected)** | 0.8756 | **0.8452** | 0.8152 | **63** | **0.1382** |
| Full (n = 736) | Random Forest | **0.8823** | 0.8403 | **0.8201** | 65 | 0.1420 |
| Full (n = 736) | Logistic Regression | 0.8813 | 0.8354 | 0.8153 | 67 | 0.1393 |

### 3. Demographic Subgroup Audit (Held-Out Test Sets @ 0.50)

| Tier | Subgroup | Test N | Recall | Precision | False Negatives (FN) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Basic Home (70k)** | Female | 8,863 | **0.7086** | 0.7564 | 1,271 |
| **Basic Home (70k)** | Male | 4,851 | 0.6915 | **0.7595** | 748 |
| **Full Clinical (UCI)** | Female | 35 | 0.8750 | 0.7778 | 1 |
| **Full Clinical (UCI)** | Male | 149 | **0.9149** | **0.8190** | 8 |

*Note:* The bootstrap CIs and subgroup audit make sample-size limits transparent: the 68.5k Basic cohort produces tight `±1.1%` CIs with near-parity across sex, whereas the 920-row UCI cohort carries wider `±5.3%` CIs and only `n = 35` female held-out patients.

### 4. Diagnostic Plots

![Calibration Reliability Curves](reports/calibration_curve.png)

![Basic Cohort Confusion Matrices](reports/confusion_matrices_basic.png)

![Full UCI Cohort Confusion Matrices](reports/confusion_matrices.png)

### 5. Screening Risk Tiers

Predicted probabilities (`predict_proba`) map to three heuristic demonstration bands (not clinically validated diagnostic guidelines):
- **Low Risk (`< 0.30`):** High negative screening sensitivity (`88.1%` Basic / `97.1%` Full test Recall above `0.30`).
- **Moderate Risk (`0.30 – 0.65`):** Intermediate band encouraging preventive check-ups and lifestyle tracking.
- **High Risk (`> 0.65`):** High-confidence escalation band recommending prompt clinical evaluation.

---

## Repository Structure

```text
hdp_system/
├── .streamlit/
│   └── config.toml                   # Native neutral-dark Streamlit theme
├── data/
│   └── raw/
│       ├── cardio_train.csv          # 70,000-row Kaggle Cardiovascular Disease CSV
│       └── heart_disease_uci.csv     # 920-row multi-site UCI Heart Disease CSV
├── models/
│   ├── basic_model.joblib            # Calibrated XGBoost Pipeline (68.5k Basic cohort)
│   ├── full_model.joblib             # XGBoost Pipeline (920-row Full UCI cohort)
│   ├── best_model.joblib             # Backward-compatible copy of full_model.joblib
│   └── model_metadata.json           # Metrics, CIs, subgroup audits, OOD bounds, runtime versions
├── reports/
│   ├── model_comparison.csv          # Full-tier candidate test metrics
│   ├── model_comparison_basic.csv    # Basic-tier candidate test metrics
│   ├── confusion_matrices.png        # Full-tier confusion matrices
│   ├── confusion_matrices_basic.png  # Basic-tier confusion matrices
│   └── calibration_curve.png         # Dual-cohort calibration reliability curves
├── src/
│   ├── __init__.py
│   ├── preprocessing.py              # Dual-cohort cleaning, CardioFeatureEngineer, OOD stats
│   ├── train.py                      # 80/20 splits, 5-fold CV, calibration gate, CIs, audits
│   ├── evaluate.py                   # Metrics, ECE, bootstrap CIs, subgroup audits, plots
│   ├── explainer.py                  # Exact TreeSHAP, OOD warnings, What-If sensitivity
│   ├── inference.py                  # Shared inference/version-check/logging service
│   ├── database.py                   # SQLAlchemy 2.x ORM (PostgreSQL + SQLite fallback)
│   └── api.py                        # FastAPI REST service (Pydantic v2 + BP order guard)
├── tests/
│   └── test_pipeline.py              # Automated pytest suite (6/6 passing)
├── app.py                            # Plain-language dual-cohort Streamlit web app
├── pytest.ini
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Local Setup & Usage

### 1. Environment Setup

```bash
git clone [https://github.com/Dhruvvv-26/Heart-Disease-Prediction-System.git](https://github.com/Dhruvvv-26/Heart-Disease-Prediction-System.git)
cd hdp_system

python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Datasets & Training

Place both raw CSVs into `data/raw/`:
- `cardio_train.csv` — [Kaggle `sulianova/cardiovascular-disease-dataset`](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
- `heart_disease_uci.csv` — [Kaggle `redwankarimsony/heart-disease-data`](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)

Train and audit both cohorts:

```bash
python -m src.train
```

### 3. Run Automated Tests

```bash
pytest -v
```

### 4. Launch the Streamlit Web App

```bash
streamlit run app.py
```

Open `http://localhost:8501`. Predictions log automatically to `data/predictions.db` (SQLite) unless `DATABASE_URL` is configured.

### 5. Launch the FastAPI Inference Service

```bash
python -m uvicorn src.api:app --reload --port 8000
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, loaded tiers, and active storage backend |
| `GET` | `/metrics` | Held-out test metrics, 95% CIs, and subgroup audits for both cohorts |
| `POST` | `/predict/basic` | 11-input Basic Home screening (enforces `ap_hi > ap_lo`), TreeSHAP drivers, OOD & What-If |
| `POST` | `/predict/full` | 13-input Full Clinical screening, TreeSHAP drivers, OOD & What-If |

Example Basic request:

```bash
curl -s [http://127.0.0.1:8000/predict/basic](http://127.0.0.1:8000/predict/basic) \
  -H "Content-Type: application/json" \
  -d '{"age":55,"sex":1,"height":174,"weight":84,"ap_hi":145,"ap_lo":92,"cholesterol":2,"gluc":1,"smoke":0,"alco":0,"active":1}' \
  | python3 -m json.tool
```

### 6. Optional: Connect PostgreSQL

Create a `.env` file (gitignored):

```env
DATABASE_URL=postgresql://USER:PASSWORD@HOST:5432/DB_NAME?sslmode=require
```

---

## Free Deployment on Streamlit Community Cloud

1. **Pin serialization versions** in `requirements.txt` (`numpy>=2.0.0,<3.0.0`, `scikit-learn==1.10.0`, `xgboost==2.1.4`) so cloud builders unpickle `models/*.joblib` without version drift.
2. **Track models and plots in Git** (keep `.env`, `.venv/`, `.pytest_cache/`, `*.db`, and optionally `data/raw/cardio_train.csv` in `.gitignore`):
   ```bash
   git add .streamlit/ app.py pytest.ini requirements.txt .gitignore README.md src/ tests/ models/ reports/
   git commit -m "Release v3: dual-cohort 70k Cardio + UCI pipelines, bootstrap CIs, subgroup audits, unified TreeSHAP, and FastAPI"
   git push -u origin main
   ```
3. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → select your repo, branch `main`, and main file `app.py`.
4. *(Optional)* Add `DATABASE_URL` in **App Settings → Secrets** for persistent cloud PostgreSQL logging.V