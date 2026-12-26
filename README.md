# SUPPORT2 Capstone: 180-Day Mortality Prediction from the First Three Hospital Days

## Project Overview
This project estimates the probability that a seriously ill hospitalised adult dies within 180 days, using only information recorded by study day 3. The final model is a tuned LightGBM classifier. It is a decision-support research prototype: **not clinically validated, never for treatment decisions.** Pillar 5 capstone, PG Diploma in AI and ML.

## Problem Statement
Palliative-care and goals-of-care teams have limited time and need to decide whom to see first. The objective is to rank patients by risk of death within 180 days early in the stay, with well-calibrated probabilities, and to check that the model behaves consistently across sex, race, income and age groups.

## Dataset
SUPPORT2 (Study to Understand Prognoses and Preferences for Outcomes and Risks of Treatments), 9,105 patients from five US teaching hospitals, 1989 to 1994.
- Source: http://hbiostat.org/data (also on the UCI repository). Data credit: Vanderbilt University Department of Biostatistics.
- Download: `support2csv.zip` from the source above (the Colab notebook downloads it automatically). A copy is in `data/raw/`.
- Target variable `died_180d`: 0 = alive at day 180, 1 = died within 180 days (4,265 positives, 46.8%).
- 17 columns recorded after day 3 or containing a prognosis are excluded to prevent leakage.

## Tools and Technologies
Python 3.13, pandas, NumPy, Matplotlib, seaborn, scikit-learn, XGBoost, LightGBM, SHAP, LIME, Streamlit and Jupyter Notebook.

## Machine Learning Model
Six models were compared (majority-class baseline, logistic regression, random forest, XGBoost, LightGBM, neural network), each inside the same preprocessing pipeline and tuned with `RandomizedSearchCV` (`N_ITER = 30`, 5-fold stratified cross-validation, ROC-AUC, `SEED = 42`) on an 80% training split. **LightGBM** was chosen on the best cross-validated AUC, with a Brier score within 0.001 of the best. The 20% test set (1,821 patients) was used once.

## Model Results
Held-out test set, LightGBM: ROC-AUC 0.785 (95% CI 0.765 to 0.806), Brier score 0.188. The 1995 SUPPORT benchmark scores 0.790 on the same patients; the difference is not significant.

Positive class (death within 180 days), threshold 0.5:
- Precision: 0.71
- Recall: 0.66
- F1-score: 0.69
- Accuracy: 0.71

Confusion matrix (1,821 test patients):
- True Positives: 566
- True Negatives: 735
- False Positives: 233
- False Negatives: 287

## Ethical AI and Fairness Audit
An out-of-fold audit across sex, race, income and age compares AUC, calibration gap and true-positive rate when the top 20% of predicted risk is flagged. Calibration is good for every group (gap under 0.01), apart from one mild over-prediction of about 4 percentage points in the highest income group. True-positive rates differ by age mostly because real death rates differ. Asian, Hispanic and "other" patients are too few for reliable conclusions.

## Limitations
- Historical data (1989 to 1994) from five US hospitals.
- Race and income categories are coarse and self-reported; small groups give wide intervals.
- The model matches but does not beat the 1995 SUPPORT benchmark.
- At the 0.5 threshold about 29% of flagged patients do not die within 180 days (233 false positives against 566 true positives), and 287 deaths are missed.
- Needs prospective validation, clinician oversight and monitoring before any real use.

## Conclusion
Day-3 information supports a well-calibrated 180-day mortality ranking (AUC about 0.785) comparable to the SUPPORT benchmark. The project demonstrates leakage-aware modelling, honest evaluation, explainability (SHAP, LIME, partial dependence) and a group-wise fairness audit, and it states clearly that the result is a method, not clearance for clinical use.

## Project Files
- Final PDF report: `SUPPORT2_Mortality_Prediction_Final_Report.pdf` (editable copies in `reports/`)
- Executed Jupyter notebooks: `notebooks/` and `colab/`
- Requirements file: `requirements.txt`

## Quick start
```bash
pip install -r requirements.txt
python -m src.train --params-json models/best_params.json   # refit and save the models (under a minute)
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb   # regenerate notebook outputs
streamlit run app/app.py             # demo app
uvicorn app.api:app --port 8000       # API (docs at /docs); needs requirements-api.txt
pytest                                # tests
# optional agent (Step 9): ollama pull qwen2.5:7b, then import docs/n8n/support2_agent_ollama.workflow.json into n8n
```

## Where things are
| Step | Deliverable |
|---|---|
| 1 Problem framing, 2 Data | `notebooks/01_problem_framing_and_data.ipynb`, `docs/data_dictionary.csv` |
| 3 Preprocessing, EDA, features | `notebooks/02_preprocessing_eda_features.ipynb`, `src/features.py` |
| 4 Models | `notebooks/03_modeling.ipynb`, `src/models.py`, `src/train.py`, `models/` |
| 5 Explainability, risks, fairness | `notebooks/04_explainability_fairness.ipynb` |
| 6 Presentations | two decks (Technical and Business), submitted separately and not stored in this repo |
| 7-9 Report, deployment (FastAPI), GenAI agent (n8n + local Ollama model) | `reports/Final_Report.md/.docx`, `app/app.py` (Streamlit), `app/api.py` (FastAPI), `src/serving.py`, `tests/`, `Dockerfile`, `docs/ci_workflow.yml`, `src/tracking.py` (MLflow), `docs/DEPLOYMENT.md`, `docs/n8n/` (n8n agent workflow, local Ollama model), `docs/GENAI_USE.md` (AI declaration), screenshots in `docs/demo/` |
| Everything for Steps 1-5 in one notebook | `notebooks/SUPPORT2_Capstone_Steps1-5_Complete.ipynb` |
| Plain-language guide | `notebooks/SUPPORT2_Steps1-4_Study_Guide.ipynb` |
| Google Colab notebook (downloads the data itself, APA references) | `colab/SUPPORT2_Capstone_Colab.ipynb` (clean) and `colab/SUPPORT2_Capstone_Colab_executed.ipynb` (executed on Colab with outputs, `SEED = 42`, `N_ITER = 30`, 0 errors) |

## Repository layout
`src/` pipeline code, `notebooks/`, `app/`, `models/` (saved pipelines, `metrics.csv`, `model_config.json`), `data/` (raw and processed), `docs/`, `images/` (all figures), `reports/` (final report), `scripts/` (notebook builders).

## Design choices
Day-3 prediction point; 17 leakage columns excluded; race, income and education not used as predictors (audited instead); zeros in vital signs treated as missing; 80/20 stratified split with seed 42; test set used once.

## Files
| Path | Description |
|---|---|
| data/raw/support2/extracted/support2.csv | Main dataset (9,105 rows). Header has 47 names but rows have 48 fields: the first is an unnamed row number. In pandas use `index_col=0`. |
| data/raw/support2/support2csv.zip, .sav, .sdd | Original zip, plus SPSS and S-Plus formats |
| data/raw/support2/uci_support2.csv | UCI copy with an `id` column; missing values appear as NaN |
| data/raw/support_sample1000/ | 1,000-patient random sample (support.*), not needed for modelling |
| docs/Csupport2.html, supportdesc.html | support2 dictionary and study notes |
| docs/Csupport.html | Sample dictionary |
| docs/hbiostat_data_page.html, uci_page.html, uci_metadata.json | Source pages and metadata, including usage terms |
| docs/pillar5_checklist.md | Assignment checklist |

## Use of AI tools (declaration)
An AI coding assistant (**Claude Code**, by Anthropic) was used to help improve the model, to build **Step 8 (FastAPI service, Streamlit demo, tests) and Step 9 (n8n agent)**, to commit and push the project files to this GitHub repository, and to produce the **demo video, which uses an AI-generated voice**. The author evaluated the narration script before the deployment was finalised and the video was produced. The optional Step 9 agent runs a **local Ollama model** (`qwen2.5:7b`) so that no case text leaves the computer and no API key is needed. The author directed and reviewed all work and is responsible for it. Full statement, guardrails and test results: [`docs/GENAI_USE.md`](docs/GENAI_USE.md).

## Credit (required)
Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics.

Reference: Knaus WA, Harrell FE, Lynn J, et al. (1995). The SUPPORT prognostic model: Objective estimates of survival for seriously ill hospitalized adults. Annals of Internal Medicine 122:191-203.

## Modelling notes
- Proposed target: death within 180 days = (death == 1) and (d.time <= 180). 4,265 positive (46.8%); no patient is censored before day 180.
- Prediction point: study day 3.
- Exclude from predictors: death, d.time, hospdead, slos, sfdm2, charges, totcst, totmcst, avtisst, aps, sps, surv2m, surv6m, prg2m, prg6m, dnr, dnrday.
- Review before use: any other field recorded after day 3.

