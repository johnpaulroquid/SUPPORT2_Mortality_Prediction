# Generative AI use statement and demo plan

## Use of AI
A generative AI coding assistant (Claude, by Anthropic) was used to assist with the coding for this project, for example drafting and debugging the pipeline in `src/`, the notebooks and the demo app. The author chose the dataset and the problem, directed the work, reviewed the results, and is responsible for the code and its conclusions.

## Checks
* AI-generated code and text can be wrong, so results were verified against saved outputs (`notebooks/`, `models/metrics.csv`) and the leakage and fairness claims were tested with experiments.
* References were checked against the publishers' records (DOI registry and proceedings pages).
* No patient-level or personal data was sent to any service; the dataset is a public research dataset.

## Demo video plan (3 to 5 minutes, to be recorded by the student)
1. Show `README.md` and the repo layout (30 s).
2. Open `notebooks/SUPPORT2_Steps1-4_Study_Guide.ipynb` and the results table (60 s).
3. Run `streamlit run app/app.py`, switch between the three presets, point out the SHAP bars and the warning banner (90 s).
4. Show one prompt and answer from the AI assistant (for example asking it to explain the fairness table) and say how you verified the answer against `notebooks/04_explainability_fairness.ipynb` (60 s).
