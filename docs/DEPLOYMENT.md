# Deployment guide (Streamlit demo)

The demo app scores a patient with the saved LightGBM pipeline and explains the estimate with SHAP.
**Research demonstration only: not clinically validated, never for treatment decisions.**

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python -m src.train --params-json models/best_params.json   # only needed if models/ is missing
streamlit run app/app.py                               # opens http://localhost:8501
```

## How it works
1. The sidebar collects day-3 information. Unchecked optional labs are passed as missing, exactly as in training.
2. `models/lightgbm.joblib` is a full scikit-learn pipeline (cleaning, clipping, imputing, scaling, encoding, model), so the app does no extra preprocessing.
3. The app shows the predicted probability and the eight largest SHAP contributions for that patient.

## Using the three presets
"Moderate example" (about 24%), "Higher-risk example" (about 88%) and "Lower-risk example" (about 13%) show how the estimate moves with coma score, age, cancer status and vital signs.

## Hosting options
* **Streamlit Community Cloud:** push the repo to GitHub, choose `app/app.py`, and use `requirements.txt`. Pin Python 3.11 to 3.13.
* **Docker:** base `python:3.12-slim`, copy the repo, `pip install -r requirements.txt`, `CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]`.

## Before any real use
Revalidate on recent local data, review the missing-data signal, add authentication and audit logging, monitor calibration by group, and obtain clinical and governance sign-off.
