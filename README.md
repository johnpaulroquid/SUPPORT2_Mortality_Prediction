# SUPPORT2 Capstone: 180-day mortality risk from the first three hospital days

Pillar 5 capstone (PG Diploma in AI and ML). A decision-support research prototype: **not clinically validated, never for treatment decisions.**

**Headline result:** tuned LightGBM, held-out ROC-AUC 0.785 (95% CI 0.765 to 0.806), Brier 0.188; the 1995 SUPPORT model scores 0.790 on the same patients (difference not significant). Well calibrated across sex, race groups and age bands; see Step 5 for the one mild gap and the limits.

## Quick start
```bash
pip install -r requirements.txt
python -m src.train                  # tune and save the models (about 2 minutes)
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb   # regenerate notebook outputs
streamlit run app/app.py             # demo app
```

## Where things are
| Step | Deliverable |
|---|---|
| 1 Problem framing, 2 Data | `notebooks/01_problem_framing_and_data.ipynb`, `docs/data_dictionary.csv` |
| 3 Preprocessing, EDA, features | `notebooks/02_preprocessing_eda_features.ipynb`, `src/features.py` |
| 4 Models | `notebooks/03_modeling.ipynb`, `src/models.py`, `src/train.py`, `models/` |
| 5 Explainability, risks, fairness | `notebooks/04_explainability_fairness.ipynb` |
| 6 Presentations | two decks (Technical and Business), submitted separately and not stored in this repo |
| 7 Report, deployment, GenAI | `reports/Final_Report.md/.docx`, `app/app.py`, `docs/DEPLOYMENT.md`, `docs/GENAI_USE.md`, screenshots in `docs/demo/` |
| Everything for Steps 1-5 in one notebook | `notebooks/SUPPORT2_Capstone_Steps1-5_Complete.ipynb` |
| Plain-language guide | `notebooks/SUPPORT2_Steps1-4_Study_Guide.ipynb` |
| Google Colab notebook (downloads the data itself, APA references) | `colab/SUPPORT2_Capstone_Colab.ipynb` (clean) and `colab/SUPPORT2_Capstone_Colab_executed.ipynb` (executed on Colab with outputs, `SEED = 42`, `N_ITER = 30`, 0 errors; same settings as the main notebook) |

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

## Credit (required)
Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics.

Reference: Knaus WA, Harrell FE, Lynn J, et al. (1995). The SUPPORT prognostic model: Objective estimates of survival for seriously ill hospitalized adults. Annals of Internal Medicine 122:191-203.

## Modelling notes
- Proposed target: death within 180 days = (death == 1) and (d.time <= 180). 4,265 positive (46.8%); no patient is censored before day 180.
- Prediction point: study day 3.
- Exclude from predictors: death, d.time, hospdead, slos, sfdm2, charges, totcst, totmcst, avtisst, aps, sps, surv2m, surv6m, prg2m, prg6m, dnr, dnrday.
- Review before use: any other field recorded after day 3.

