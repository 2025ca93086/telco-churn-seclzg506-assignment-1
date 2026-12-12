# Telco Customer Churn: Cloud-Native Data Science Pipeline

| Phase | Description | Status |
|---|---|---|
| **0** | **Project setup, environment, and repo hygiene** | **In progress (this README)** |
| 1 | Dataset and business understanding (1.1, 1.2) | Not started |
| 2 | Data pipeline: ingestion, pre-processing, EDA (1.2 to 1.4) | Not started |
| 3 | DataOps: 3-minute schedule on Prefect (1.5) | Not started |
| 4 | ML pipeline: two models, evaluation, MLOps (2.1 to 2.4) | Not started |
| 5 | API access to Prefect details (3.1, 3.2) | Not started |
| 6 | Evidence, report, viva | Not started |


## 1. Objective

Build a cloud-based data science application that has:

1. A **data pipeline** (ingestion, pre-processing, EDA, scheduled and logged every 3 minutes)
2. A **machine learning pipeline** (two models, 70/30 split, evaluation, metric logging)
3. **API access** to application details (flows, deployments, runs) via built-in APIs

**Business problem:** predict which telecom customers are likely to churn, so a retention team can intervene early.
**Dataset:** IBM Telco Customer Churn (Kaggle). Details are recorded in `DATA.md` once downloaded.
 
---

## 2. Tech stack (all open source)

| Layer | Tool |
|---|---|
| Language | Python 3 |
| Orchestration and dashboard | Prefect (Open Source server and UI) |
| Data and statistics | pandas, NumPy, SciPy, statsmodels |
| Visualization | matplotlib, seaborn |
| Machine learning | scikit-learn, joblib |
| Experiment tracking | MLflow (if available in the lab) or Prefect artifacts |
| API access | Prefect REST API plus `requests` |
| Version control | Git |

Exact versions are pinned in `requirements.txt` once the environment is verified.
 
---


## 3. Repository layout

```
telco-churn/
├── flows/            # Prefect flows (data pipeline, ML pipeline)
├── src/              # Task logic: ingest, preprocess, eda, train
├── api/              # Scripts that call the Prefect API
├── data/
│   ├── raw/          # Original dataset (never modified, not committed)
│   └── processed/    # Pipeline outputs (regenerated, not committed)
├── models/           # Trained models (not committed)
├── reports/figures/  # EDA and evaluation plots (regenerated)
├── logs/             # Server logs and PID file (not committed)
├── env.sh            # Environment variables and venv activation
├── setup.sh          # One-command environment restore
├── requirements.in   # Direct dependencies
├── requirements.txt  # Pinned dependencies (after pip freeze)
├── DATA.md           # Dataset source, license, hash, counts
└── README.md
```
 
---

## 4. Environment and persistence rules

The lab VM only preserves `~/workspace`. Anything outside it is lost when the VM is **terminated**.

- The project lives in `~/workspace/telco-churn/`.
- The virtual environment is `.venv/` inside the project.
- Prefect state is redirected into the project via `PREFECT_HOME=<project>/.prefect`, so run history survives a termination.
- Use **Stop VM** between sessions, not **Terminate VM**, until grading is complete.
- Keep the portal window open while working; closing it disconnects the session.

---

## 5. Quick start

```bash
# 1. Clone (first time only)
git clone <repo-url> ~/workspace/telco-churn
cd ~/workspace/telco-churn
 
# 2. Restore the environment and start the Prefect server
chmod +x setup.sh
./setup.sh
 
# 3. Load the environment in your own terminal
source env.sh
 
# 4. Open the dashboard
#    UI:       http://127.0.0.1:4200
#    API docs: http://127.0.0.1:4200/docs
```

Other commands:

```bash
./setup.sh --reinstall   # force a dependency reinstall
./setup.sh --stop        # stop the background Prefect server
```
 
---