# Deployment and MLOps guide

The saved LightGBM pipeline can be served two ways: a **FastAPI service** (a local API that other programs can call) and a **Streamlit demo** (a point-and-click page). Both use the same model file and the same scoring code path.

**Research demonstration only: not clinically validated, advisory only, never for treatment decisions.**

## 1. Local API (FastAPI)

```bash
pip install -r requirements.txt -r requirements-api.txt
python -m src.train --params-json models/best_params.json   # only needed if models/ is missing
uvicorn app.api:app --port 8000                              # interactive docs: http://localhost:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check; also confirms the model loads |
| `GET /model-info` | Model, target, input features, test metrics (AUC 0.785, Brier 0.188), benchmark and disclaimer |
| `POST /predict` | Day-3 fields in, risk and top eight SHAP drivers out |

Example:

```bash
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "age": 78, "sex": "female", "dzgroup": "MOSF w/Malig", "ca": "metastatic", "num_co": 3,
  "scoma": 44, "hday": 5, "meanbp": 55, "hrt": 125, "resp": 32, "temp": 38.2}'
```

returns `risk_180d` (about 0.88 for this patient), the study average (0.468), the main drivers with direction, the list of fields that were not supplied, and the advisory notice. Optional lab values (`wblc`, `pafi`, `alb`, `bili`, `crea`, `sod`, `ph`, `glucose`, `bun`, `urine`) and daily-living scores (`adlp`, `adls`, `adlsc`) may be omitted; missing is treated as missing, exactly as in training.

**Input checks.** Requests are validated against clinical ranges (for example age 18 to 110, coma score 0 to 100, temperature 32 to 42 C). Unknown fields, out-of-range values and wrong categories return HTTP 422, so bad input never reaches the model. Race, income and education are not accepted: they are not predictors.

Demo recording: `docs/demo/api_demo.gif` shows `/health`, a prediction for the higher-risk example (risk about 0.88 with SHAP drivers) and the validation guardrail rejecting age 5 and coma score 150 with HTTP 422.

Files: `app/api.py` (endpoints and validation), `src/serving.py` (loading, scoring, SHAP), `tests/` (below).

## 1b. Agent front end (n8n + local Ollama model, optional Step 9)

`docs/n8n/` contains two n8n workflows in which an AI agent turns a free-text case description into a `/predict` call, shows the values it sent, and explains the result with the advisory notice:

* `support2_agent_ollama.workflow.json`: a **local model through Ollama** (`qwen2.5:7b`), chosen so that no case text leaves the computer and no API key or account is needed. Tested end to end through n8n's chat endpoint.
* `support2_agent.workflow.json`: the same agent with Anthropic Claude; needs the user's own API key, not run end to end.

Run order: `uvicorn app.api:app --port 8000`, `ollama serve` (model pulled once with `ollama pull qwen2.5:7b`), start n8n, import the workflow and open its chat. Use `127.0.0.1` rather than `localhost` (n8n may resolve `localhost` to IPv6, which Ollama does not listen on). Keep the chat on the local machine: it has no login. Details, test results and troubleshooting are in `docs/n8n/README.md`; the AI-use declaration is in `docs/GENAI_USE.md`.

## 2. Streamlit demo

```bash
streamlit run app/app.py        # http://localhost:8501
```

Sliders for day-3 information, three presets (about 24%, 88% and 13% risk), and a SHAP bar chart. Screenshots are in `docs/demo/`.

## 3. Docker

```bash
docker build -t support2-api .
docker run --rm -p 8000:8000 support2-api      # then open http://localhost:8000/docs
```

The image copies only `src/`, `app/` and `models/` (the saved pipelines), installs the pinned requirements, installs the OpenMP runtime that LightGBM needs, and has a health check on `/health`. **Note:** the Dockerfile was written but not built in the development environment (no Docker available there), so build it once before relying on it.

## 4. Tests, lint and continuous integration

```bash
pytest          # 14 tests
ruff check .
```

* `tests/test_api.py`: health, model info, a valid prediction (probability, eight drivers, advisory notice), risk ordering (lower-risk < moderate < higher-risk preset), optional labs changing the estimate, and rejection of invalid input (age 5, unknown sex, coma score 150, temperature 60, unknown disease group, unknown field, missing required field).
* `tests/test_model.py`: the saved model reproduces the reported held-out ROC-AUC (within 0.002 of `models/metrics.csv`, and between 0.78 and 0.79), and no leakage or sensitive column is among the 26 inputs.
* `docs/ci_workflow.yml` is the GitHub Actions workflow that runs lint and tests on every push and pull request (Python 3.13, pinned requirements). To activate it, copy it to `.github/workflows/ci.yml` (pushing a workflow file needs a GitHub token with the `workflow` scope: `gh auth refresh -s workflow`).

## 5. Experiment tracking (MLflow)

```bash
pip install -r requirements-mlops.txt
python -m src.tracking                     # logs models/metrics.csv, settings and model files, without retraining
python -m src.train --mlflow               # retrain, then log
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
```

One parent run holds the shared settings (seed 42, 5 folds, 30 search iterations); one nested run per model holds its tuned parameters, cross-validated and test metrics, and the model file. The local store (`mlflow.db`) is not committed.

## 6. Versioning and rollback

* **Code and model files** are versioned together in Git: `models/*.joblib`, `models/best_params.json`, `models/metrics.csv` and `models/model_config.json` (seed, library versions, data split sizes) change only in a commit.
* **Release:** tag a commit (for example `v1.0.0`) when the metrics and tests pass; build the Docker image from that tag and label it with the tag.
* **Rollback:** redeploy the previous tag or image. Because the model file is a full pipeline, rolling back needs no other change. `/model-info` shows which metrics the running model reports.
* **Retraining rule:** `python -m src.train --params-json models/best_params.json` refits with stored settings in under a minute; any new model must pass `tests/test_model.py` and match or beat the reported AUC and Brier score on held-out data before it replaces the old one.

## 7. Monitoring plan

| What | How often | Alert if |
|---|---|---|
| Calibration (predicted vs observed death rate), overall and by sex, race group, age band and income | Monthly, once outcomes are known | Gap above 0.05 in any large group, or the highest-income over-prediction (4 points here) grows |
| Discrimination (ROC-AUC) on recent cases | Quarterly | Falls below 0.75 (about 0.03 under the validated 0.785) |
| Flag rate at the chosen threshold, overall and by group | Weekly | Changes by more than 5 points from the pilot baseline |
| Input drift: share of missing values and range of each day-3 field, especially the daily-living score (`adlp`), which is a top driver and a data-collection signal | Weekly | A field's missing rate or mean shifts by more than 10 percent from training |
| API health: errors, latency, 422 rate | Continuous | Error rate above 1 percent or `/health` fails |
| Clinical use: reviews opened, overrides, time to goals-of-care conversation | Monthly | Overrides rise or alerts are ignored (alert fatigue) |

Every request and response (without free-text identifiers) should be written to an access-controlled audit log so any estimate can be traced to the model version that produced it.

## 8. Hosting options

* **Local or hospital-internal server:** run the Docker image behind the organisation's authentication and TLS.
* **Streamlit Community Cloud:** for the demo only; push the repo to GitHub and choose `app/app.py` (Python 3.11 to 3.13). Not suitable for any real patient data.
* **Cloud container service** (for example Cloud Run or Azure Container Apps): possible with the same image, not set up here because it adds cost and exposure for a research demonstration.

## 9. Before any real use

Revalidate and recalibrate on recent local data; review and probably replace the missing-data signal; set the review threshold on validation data from the team's capacity; add authentication, encryption and audit logging; run a silent pilot with clinician review; and obtain clinical, privacy and governance sign-off. The model must never be used to limit treatment.
