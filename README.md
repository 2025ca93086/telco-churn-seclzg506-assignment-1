# Telco Customer Churn: Cloud-Native Data Science Pipeline

| Phase | Description | Status |
|---|---|---|
| 0 | Project setup, environment, and repo hygiene | ✅ |
| 1 | Dataset and business understanding (1.1) | ✅|
| 2 | Data pipeline: ingestion and pre-processing (1.2, 1.3) | ✅ |
| 2 | Data pipeline: EDA (1.4) | ✅ |
| 3 | DataOps: 3-minute schedule on Prefect (1.5) | ✅  |
| 4 | ML pipeline: two models, evaluation, MLOps (2.1 to 2.4) | In progress |
| 5 | API access to Prefect details (3.1, 3.2) | In progress |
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
| Language | Python 3 (v3.12.x)|
| Orchestration and dashboard | Prefect (Open Source server and UI) |
| Data and statistics | pandas, NumPy, SciPy, statsmodels |
| Visualization | matplotlib, seaborn |
| Machine learning | scikit-learn, joblib |
| Experiment tracking | MLflow local file store and Prefect artifacts |
| API access | Prefect REST API plus `requests` |
| Version control | Git |

Exact versions are pinned in `requirements.txt` once the environment is verified.
 
---


## 3. Repository layout

```
telco-churn/
├── flows/data_pipeline.py  # Prefect flow and 3-minute schedule (1.5)
├── api/fetch_details.py    # Prefect REST API client: flows, deployments, runs, logs (3.1, 3.2)
├── src/ingest.py           # Ingestion (1.2)
├── src/preprocess.py       # Pre-processing (1.3)
├── docs/                   # Business understanding (1.1)
├── reports/api/            # Raw JSON and formatted output from the API script (3.2)
├── data/
│   ├── raw/                # Original dataset (not committed)
│   └── processed/          # Pipeline outputs (not committed)
├── env.sh                  # Environment variables and venv activation (Linux)
├── setup.sh                # One-command environment restore (Linux)
├── requirements.in         # Direct dependencies
├── requirements.txt        # Pinned dependencies
├── DATA.md                 # Dataset source, license, hash, counts
└── README.md
```

EDA, ML and API code is still to be added.

---

## 4. Environment and persistence rules

The lab VM only preserves `~/workspace`. Anything outside it is lost when the VM is **terminated**.

- The project lives in `~/workspace/telco-churn/`.
- The virtual environment is `.venv/` inside the project.
- Prefect state is redirected into the project via `PREFECT_HOME=<project>/.prefect`, so run history survives a termination.
- Use **Stop VM** between sessions, not **Terminate VM**, until grading is complete.
- Keep the portal window open while working; closing it disconnects the session.

---

## 5. How to run the data pipeline

You need Python 3.12, Git and the dataset from the source listed in `DATA.md`. Put the CSV in `data/raw/`. Do not open and save it in Excel, as this can fail the hash check.

Use two terminals: one for the Prefect server and one for the pipeline. Run all commands from the project root.

### Windows (PowerShell)

Terminal 1:

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PREFECT_HOME = "$PWD\.prefect"
prefect server start
```

Terminal 2:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
$env:PREFECT_HOME = "$PWD\.prefect"
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
python -m flows.data_pipeline --once
```

### Mac

Terminal 1:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PREFECT_HOME="$PWD/.prefect"
prefect server start
```

Terminal 2:

```bash
source env.sh
python -m flows.data_pipeline --once
```

### Linux (lab VM)

```bash
./setup.sh      # creates the venv, installs packages, starts the server
source env.sh
python -m flows.data_pipeline --once
```

`./setup.sh --stop` stops the server.

### Run once or on a schedule

| Command | What it does |
|---|---|
| `python -m flows.data_pipeline --once` | Runs ingestion and pre-processing once |
| `python -m flows.data_pipeline` | Runs them every 3 minutes until you press Ctrl+C |

### What you should see

- Each run ends with `Finished in state Completed()`.
- `data/processed/churn_clean.csv`: cleaned data, for EDA.
- `data/processed/churn_model_ready.csv`: encoded data, for ML. `Churn` is mapped to 0/1; categorical features are one-hot encoded with the first level as a reference (binary features become a single 0/1 column). This avoids inventing an order between categories and redundant dummy columns. It is not scaled; fit any scaler on the training split only.
- Dashboard and logs: http://127.0.0.1:4200

## 6. Run the ML pipeline

With the environment active, run:

```bash
python -m flows.ml_pipeline
```

The flow compares Logistic Regression and Random Forest using training-only cross-validation to choose decision thresholds, then reports final metrics on the held-out test split. See [`docs/ml.md`](docs/ml.md) for model rationale, evaluation details, and output paths.

Each model run logs its parameters, CV/test metrics, fitted model, and confusion-matrix plot to the `telco-churn` MLflow experiment stored in `mlruns/`. To compare runs in the UI after training, run `mlflow ui --backend-store-uri file:./mlruns --host 127.0.0.1 --port 5000` from the project root and open <http://127.0.0.1:5000>.

## 7. Fetch Prefect details through the REST API (3.1, 3.2)

Prefect's dashboard is only a client of the Prefect server's REST API. `api/fetch_details.py` calls that same API directly with `requests` and shows what the dashboard shows: flows, deployments, recent runs and logs. The script is read-only: it only sends `filter` queries and changes nothing on the server.

### Prerequisites

- The Prefect server is running (`prefect server start`), see section 5.
- The scheduled pipeline has been started at least once with `python -m flows.data_pipeline` (not `--once`). That creates the deployment `data-pipeline-every-3-min` and, after a few minutes, a history of runs to list. Without it the deployments table is empty.
- The virtual environment is **active** in the terminal you run the script from. Otherwise Python cannot find `requests` (`ModuleNotFoundError`).
- `PREFECT_API_URL` is set to `http://127.0.0.1:4200/api`. It is also the default, so the script works without it.

### Run it

Windows (PowerShell), from the project root:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
python -m api.fetch_details
```

Linux / Mac: `source env.sh`, then `python -m api.fetch_details`.

| Option | Effect |
|---|---|
| `--runs N` | Number of recent flow runs to list, 1 to 200 (default 10) |
| `--run-id <uuid>` | Fetch logs for this flow run (default: the most recent run) |
| `--log-limit N` | Maximum number of log lines to show, 1 to 200 (default 15) |

The script exits with code 0 on success, 1 if the API cannot be reached or rejects a request, and 2 for an invalid option, each with a one-line explanation.

### What it calls

Every endpoint is a `POST` with a JSON filter body. The paths and payload fields were checked against the server's own Swagger page at <http://127.0.0.1:4200/docs> (Prefect 3.4.x), because they differ between versions.

| Detail | Endpoint | Payload sent |
|---|---|---|
| Flows | `POST /flows/filter` | `{"sort": "NAME_ASC", "limit": 50}` |
| Deployments: name, cron schedule, status | `POST /deployments/filter` | `{"sort": "NAME_ASC", "limit": 50}` |
| Flow runs: last 10 with state and timestamps | `POST /flow_runs/filter` | runs whose expected start is before now, `"sort": "EXPECTED_START_TIME_DESC"`, `"limit": 10` |
| Logs for a run | `POST /logs/filter` | `{"logs": {"flow_run_id": {"any_": ["<run id>"]}}, "sort": "TIMESTAMP_ASC", "limit": 15}` |

Notes on the Prefect 3 response shape:

- A deployment's schedule is a list, at `schedules[].schedule.cron` (or `interval` / `rrule`). The script prints it as `cron */3 * * * *`.
- The run state is in `state_name` (for example `Completed`). Future `Scheduled` runs are left out of the "last 10" table, because they have not started yet.
- The deployment status (`READY`) comes from the `status` field of the deployment.

### Output

The script prints tables and saves everything under `reports/api/`:

| File | Content |
|---|---|
| `formatted_output.txt` | The tables below, as printed |
| `raw_flows.json`, `raw_deployments.json`, `raw_flow_runs.json`, `raw_logs.json` | For each call: the URL, the request payload and the untouched JSON response |

Each run overwrites these files, so rerun the script when you want fresh evidence. Example output (captured after the scheduled pipeline had run twice):

```text
DEPLOYMENTS  (POST /deployments/filter)
+---------------------------+---------------------+------------------+--------+--------+
| name                      | flow                | schedule         | paused | status |
+---------------------------+---------------------+------------------+--------+--------+
| data-pipeline-every-3-min | telco-data-pipeline | cron */3 * * * * | False  | READY  |
+---------------------------+---------------------+------------------+--------+--------+

LAST 10 FLOW RUNS  (POST /flow_runs/filter)
+---------------------+---------------------+---------------------------+-----------+---------------------+---------------------+----------+
| run name            | flow                | deployment                | state     | started             | ended               | duration |
+---------------------+---------------------+---------------------------+-----------+---------------------+---------------------+----------+
| free-porpoise       | telco-data-pipeline | data-pipeline-every-3-min | Completed | 2026-12-19 06:45:04 | 2026-12-19 06:45:23 | 18.4s    |
| refreshing-elephant | telco-data-pipeline | data-pipeline-every-3-min | Completed | 2026-12-19 06:42:01 | 2026-12-19 06:42:10 | 9.0s     |
| orange-spaniel      | telco-data-pipeline | -                         | Completed | 2026-12-19 06:33:04 | 2026-12-19 06:33:11 | 6.9s     |
| notorious-jaybird   | telco-data-pipeline | -                         | Completed | 2026-12-19 06:32:28 | 2026-12-19 06:32:36 | 8.0s     |
+---------------------+---------------------+---------------------------+-----------+---------------------+---------------------+----------+
```

Runs with `-` as the deployment were started with `--once`, so they belong to no deployment. The full output also includes the flows table and the logs of the latest run.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'requests'` | The virtual environment is not active. Run `.\.venv\Scripts\Activate.ps1` first. |
| `Cannot reach the Prefect API at ...` | The server is not running, or `PREFECT_API_URL` points elsewhere. Start `prefect server start`. |
| Deployments table says `(no rows)` | The scheduled mode has not been started. Run `python -m flows.data_pipeline` and leave it running. |
| Fewer than 10 runs listed | Fewer runs have started so far. Wait a few more 3-minute cycles. |
| `error: argument --runs: must be between 1 and 200` | The Prefect API caps `limit` at 200 per request. |
