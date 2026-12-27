---
title: "Predicting 180-Day Mortality in Seriously Ill Hospitalized Adults: SUPPORT2 Capstone Report"
subtitle: "PG Diploma in AI and ML, Pillar 5 Capstone"
author: "John Paul Roquid"
date: "December 2026"
---

# 1. Summary

This project builds and evaluates a model that estimates the probability that a seriously ill adult dies within 180 days, using only information available by study day 3 of the hospital stay. The intended use is decision support: helping palliative-care and goals-of-care teams decide whom to see first. The data come from the SUPPORT study (SUPPORT Principal Investigators, 1995), and the prediction target follows the original SUPPORT prognostic model (Knaus et al., 1995).

The best model, a tuned LightGBM classifier (Ke et al., 2017), reaches a held-out ROC-AUC of 0.785 (95% CI 0.765 to 0.806) and a Brier score of 0.188 (Brier, 1950). At the default 0.5 threshold it finds 566 of the 853 patients who died within 180 days (recall 0.664) and raises 233 false alerts among 968 survivors; 71% of flagged patients die (precision 0.708). This matches, but does not beat, the original 1995 SUPPORT model (AUC 0.790 on the same patients; the difference is not statistically significant). Predictions are well calibrated across sex, race groups and age bands, with one mild over-prediction for the highest-income group. The model is served through a validated local FastAPI service (Step 8) and, as an optional extra, through a chat agent built in n8n that uses a local Ollama language model so that no case text leaves the computer (Step 9). The data are historical (1989 to 1994), so the results demonstrate a method and are not evidence of clinical readiness.

# 2. Problem framing (Step 1)

**Question.** Using only day-3 information, what is the chance that a patient dies within 180 days? The answer is meant to help clinical teams prioritize early palliative-care review and goals-of-care conversations when review capacity is limited.

**Task.** Supervised binary classification that outputs a probability. Target: `died_180d` = 1 if `death == 1` and `d_time <= 180`, otherwise 0. There are 4,265 positives among 9,105 patients (46.8%). Every survivor was followed for at least 344 days, so no label is censored.

**Data rule.** Only fields recorded by day 3 may be predictors. Outcomes, later-stay measures and pre-built prognoses are excluded. Race, income and education are not used as predictors; they are kept to audit fairness (Hardt et al., 2016; Obermeyer et al., 2019).

**Technical metrics.**

* **ROC-AUC** (primary): how well the model ranks patients who die above those who survive.
* **PR-AUC**: the precision and recall trade-off for the positive class.
* **Brier score and calibration curves**: the output is read as a probability, so predicted risks must match observed rates (Brier, 1950; Naeini et al., 2015).
* **Precision, recall and F1** at stated thresholds.
* **Precision and recall in the top 20% highest-risk patients**, which matches a review team that can see only a fixed share of patients.

**Business KPIs (to be measured in a pilot, not claimed here).**

| Business KPI | Linked technical metric |
|:---------------------------|:----------------------------|
| Share of patients who later die that are reviewed early | Recall in the top 20% |
| Share of reviews that go to genuinely high-risk patients | Precision in the top 20% |
| Time from admission to a documented goals-of-care conversation | Ranking quality (AUC) |
| Non-beneficial intensive treatment near end of life | Calibration of high-risk predictions |
| Clinician alert burden (reviews per 100 admissions) | Choice of threshold or review fraction |
| Clinician trust and acceptance | Calibration and explainability |

**Benchmark and assumptions.** The dataset includes the original SUPPORT model's 6-month survival estimate (`surv6m`). It is not used as a predictor but serves as a yardstick (Knaus et al., 1995). The data are from five US teaching hospitals, 1989 to 1994, so this is a demonstration of method rather than a deployable model.

# 3. Data (Step 2)

The data come from the SUPPORT2 table: 9,105 seriously ill adults at five US medical centers, 1989 to 1994 (SUPPORT Principal Investigators, 1995). Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics (n.d.). The raw table has 47 columns and no duplicate rows.

**Variable groups.** The dictionary below summarizes the roles; the full list with units and observed values is in `docs/data_dictionary.csv`.

| Variables | Meaning | Role |
|:----------------------|:------------------------------|:-----------|
| age, sex, dzgroup, ca, num_co, diabetes, dementia | Demographics, disease group (8 groups), cancer status, comorbidities | Predictors |
| scoma, hday | Coma score 0 to 100; day in hospital at study entry | Predictors |
| meanbp, hrt, resp, temp | Day-3 vital signs | Predictors |
| wblc, pafi, alb, bili, crea, sod, ph, glucose, bun, urine | Day-3 laboratory values | Predictors |
| adlp, adls, adlsc | Activities of daily living (patient, surrogate, calibrated) | Predictors |
| death, d_time, hospdead, slos, sfdm2 | Outcomes and follow-up | Excluded |
| charges, totcst, totmcst, avtisst, dnr, dnrday | Information that continues after day 3 | Excluded |
| aps, sps, surv2m, surv6m, prg2m, prg6m | Pre-built prognoses | Excluded (`surv6m` kept for comparison only) |
| race, income, edu | Demographic and socioeconomic | Audit only |

**Leakage control.** Seventeen columns were excluded because they are outcomes, are only known after day 3, or already contain a prognosis: death, d_time, hospdead, slos, sfdm2, charges, totcst, totmcst, avtisst, dnr, dnrday, prg2m, prg6m, surv2m, surv6m, aps and sps. The redundant `dzclass` column was dropped. This leaves 26 predictors. A model that used the excluded columns would look better but could not be used on day 3, which is target leakage (Kaufman et al., 2012). In a deliberate test, adding the excluded columns raised cross-validated AUC from 0.774 to between 0.796 and 0.840 (table below), which shows why the exclusions matter.

| Columns added to the clean model | CV AUC |
|:------------------------------------------|:------:|
| None (clean model) | 0.774 |
| Length of stay | 0.796 |
| SUPPORT model estimate | 0.799 |
| Pre-built physiology scores (APS, SPS) | 0.801 |
| Later-stay treatment intensity and DNR timing | 0.840 |

: Leakage demonstration: cross-validated AUC when forbidden columns are added. The gains cannot be used on day 3.

**Class balance.** 4,265 of 9,105 patients (46.8%) died within 180 days, so the two classes are fairly balanced and class imbalance is not a major concern. Re-weighting the classes changed CV AUC by about 0.0001, so no resampling such as SMOTE (Chawla et al., 2002) was needed.

**Missing values and outliers.** Missing values are common, because many laboratory tests are only done when a doctor thinks they are needed. Several measurements are missing in large shares of patients: patient-reported daily-living score 62%, urine output 53%, glucose 49%, BUN 48% and albumin 37% (Figure 1). Missingness is informative: mortality is 56% when the patient-reported score (`adlp`) is missing and 31% when it is recorded, so missing-value flags were kept (Little & Rubin, 2019). A value of exactly 0 for blood pressure, heart rate, respiratory rate, white cell count and glucose is not physiological and was treated as missing. Skewed laboratory values have long right tails.

![Figure 1. Share of missing values by variable.](../images/02_missing_values.png){width=55%}

# 4. Preprocessing and features (Step 3)

Everything that learns from data (clipping limits, medians, scaling, one-hot levels) is fitted inside a scikit-learn pipeline (Pedregosa et al., 2011) on training folds only, so no information from the test set leaks into training. The pipeline has four stages:

1. A clinical cleaner: zeros to missing, domain features (shock index, BUN-to-creatinine ratio, eight clinical threshold flags and their count) and a log transform of skewed labs.
2. A winsorizer that clips each numeric column at the 0.5th and 99.5th percentiles of the training data. Extreme values are not deleted, because every patient is kept.
3. Median imputation plus a missing-value flag for every column that has missing values (Little & Rubin, 2019).
4. Standardization of numeric columns and one-hot encoding of sex, disease group and cancer status.

The final matrix has 66 columns.

**What the exploration showed.** No single variable is strong: the best single-variable AUCs are around 0.6 (coma score, daily-living scores, hospital day at entry and age), so predictive skill comes from combining many weak signals. Disease group and cancer status separate risk clearly: patients with multi-organ failure with malignancy, or in coma, have about 75% mortality, compared with 27% for heart failure. The strongest correlations are `adls` with `adlsc` (almost the same variable), creatinine with BUN (0.78) and `adlp` with `adlsc` (0.58). Highly correlated columns were not dropped, because tree models are unaffected and regularization stabilizes the linear model.

**Ablation (5-fold CV AUC, LightGBM).** Removing one ingredient and checking whether the result gets worse gives: full recipe 0.770; without missing flags 0.761; without domain features 0.770; SUPPORT-style normal-value imputation 0.764. Missing flags clearly help (about 0.008 to 0.009 AUC for both models tested). Domain features change AUC by 0.002 or less but are readable by clinicians, so they were kept for interpretability.

**Feature selection and PCA.** Feature selection by mutual information did not help: CV AUC keeps rising as more features are kept, and 30 features lose about 0.01 AUC (10 features lose about 0.04), so all 66 columns were kept and regularization controls noise. PCA was used to understand the data only: the first component explains about 13.5% of the variance and 15 components are needed for 80%, so the predictors carry mostly independent information. Compression also hurt accuracy (logistic regression on 20 components 0.687 versus 0.765).

**Final preprocessing decisions:** zeros to missing; log transform and winsorizing; median imputation with missing flags; standardization and one-hot encoding; domain features kept; no hard feature selection and no PCA in the final models.

# 5. Models and results (Step 4)

Six models were compared, each inside the same preprocessing pipeline and tuned by randomized search (Bergstra & Bengio, 2012) with scikit-learn's `RandomizedSearchCV` (Pedregosa et al., 2011): 30 random configurations per model, 5-fold stratified cross-validation, ROC-AUC as the selection metric, training set only (80%, 7,284 patients). The test set (20%, 1,821 patients) was scored once. The random seed is 42 throughout.

| Model | Description |
|:----------------|:-----------------------------------------------|
| Baseline (prior) | Predicts the average risk for every patient; the minimum standard any model must exceed |
| Logistic regression | A linear model of the log-odds; simple and transparent |
| Random forest | An ensemble of decision trees trained on bootstrap samples (Breiman, 2001) |
| XGBoost and LightGBM | Gradient-boosted trees, each correcting the errors of its predecessors (Chen & Guestrin, 2016; Friedman, 2001; Ke et al., 2017) |
| Neural network (MLP) | Layers of weighted units with non-linear activations |

: Models compared.

| Model | CV AUC | Test AUC | Test 95% CI | Test Brier |
|:---------------------|:------:|:------:|:-------------:|:------:|
| Baseline (prior) | 0.500 | 0.500 | n/a | 0.249 |
| Logistic regression | 0.765 | 0.768 | 0.748 to 0.788 | 0.195 |
| Random forest | 0.770 | 0.783 | 0.762 to 0.803 | 0.193 |
| XGBoost | 0.773 | 0.785 | 0.765 to 0.806 | 0.187 |
| **LightGBM** | **0.774** | **0.785** | **0.765 to 0.806** | **0.188** |
| Neural network (MLP) | 0.767 | 0.767 | 0.747 to 0.789 | 0.195 |

: Cross-validation and held-out test results.

The three tree-based models are the best and are statistically indistinguishable from one another; they beat logistic regression by 0.015 to 0.018 AUC. Cross-validation and test results agree closely, so the models are not overfitted to the training data. All models improve strongly on the baseline Brier score of 0.249. The 95% interval around each test AUC is about plus or minus 0.02 because the test set has 1,821 patients, so tiny differences are not meaningful. LightGBM was chosen as the primary model because it has the best cross-validated AUC (0.774) and a Brier score within 0.001 of the best (0.188 versus 0.187 for XGBoost); XGBoost would serve equally well.

**Curves and calibration.** The ROC and precision-recall curves of the three tree models almost overlap and sit above logistic regression and the neural network (Figure 2). Calibration is close to the diagonal for all models (expected calibration error 0.02 to 0.06, random forest worst; Naeini et al., 2015), so a predicted "70%" means about 70 in 100 similar patients.

![Figure 2. ROC curves, precision-recall curves and calibration on the held-out test set.](../images/04_roc_pr_calibration.png){width=100%}

**Comparison with the SUPPORT benchmark.** A paired bootstrap (Efron & Tibshirani, 1993) on the same 1,821 test patients shows the SUPPORT model scores AUC 0.790. LightGBM, XGBoost and random forest are 0.004 to 0.007 lower and the intervals include 0 (LightGBM: difference -0.004, interval -0.019 to +0.011), so the models match but do not beat the 1995 benchmark. The neural network is 0.022 lower and clearly different.

**Operating points (LightGBM, test set).** The threshold turns a probability into a review decision. The table below shows the trade-off.

| Threshold | Flagged | Precision | Recall | F1 |
|:------:|:------:|:------:|:------:|:------:|
| 0.3 | 72.6% | 0.573 | 0.887 | 0.696 |
| 0.4 | 57.7% | 0.653 | 0.804 | 0.721 |
| **0.5** | **43.9%** | **0.708** | **0.664** | **0.685** |
| 0.6 | 30.5% | 0.795 | 0.518 | 0.627 |
| 0.7 | 21.0% | 0.856 | 0.385 | 0.531 |
| 0.8 | 10.7% | 0.908 | 0.208 | 0.338 |

: Test-set operating points for LightGBM. The default 0.5 was fixed in advance.

A threshold of 0.4 gives the best F1 (0.721) but flags 58% of patients, which is too many for a limited team; a threshold of 0.7 flags 21% with 86% precision. Reviewing the top 10% of patients by predicted risk gives precision 0.91 but reaches only 19% of deaths; the top 20% (364 patients) gives precision 0.85 and recall 0.365 (base rate 0.47); the top 30% gives 0.80 and 0.51. The right operating point depends on review capacity and on the harm of missing a patient versus an unnecessary review, which is a clinical decision. In a real deployment the threshold should be set on validation or pilot data, not on the test set.

**Confusion matrix and classification report (threshold 0.5).**

| | Predicted: survived | Predicted: died |
|:-------------------|:----------------:|:----------------:|
| Actual: survived (968) | 735 (true negatives) | 233 (false positives) |
| Actual: died (853) | 287 (false negatives) | 566 (true positives) |

: Confusion matrix on the 1,821 held-out patients.

| Class | Precision | Recall | F1 | Support |
|:--------------|:------:|:------:|:------:|:------:|
| Survived (0) | 0.719 | 0.759 | 0.739 | 968 |
| Died within 180 days (1) | 0.708 | 0.664 | 0.685 | 853 |
| Accuracy | | | 0.714 | 1,821 |
| Macro average | 0.714 | 0.711 | 0.712 | 1,821 |

: Classification report. Output of the notebook's classification report at threshold 0.5.

The model correctly identifies 566 of the 853 patients who died (recall 0.664) and 735 of the 968 who survived (specificity 0.759). It misses 287 deaths and raises 233 false alerts, so about 71% of the 799 flagged patients do die within 180 days. A missed death means a patient receives no early review; a false alert means an unnecessary review or possible distress. These errors carry different costs, which is why the operating point is a clinical choice.

# 6. Explainability, risks and fairness (Step 5)

## 6.1 Model risks and limitations

* **Class imbalance:** the classes are 47% and 53%; re-weighting changes CV AUC by 0.0001 (section 3).
* **Data leakage:** columns known only after day 3, or already a prognosis, were excluded (Kaufman et al., 2012) and the effect was demonstrated (section 3).
* **Overfitting:** random forest fits the training data almost perfectly (train AUC 0.935 versus test 0.783), which is typical of forests and the reason models are judged on held-out data. LightGBM and XGBoost show a moderate to large gap (0.07 and 0.12); logistic regression and the neural network barely overfit (under 0.02). The held-out scores (CV and test) agree for every model, and the learning curve shows validation AUC flattening as data grow, so more data of the same kind would help only slightly (Figure 3). Controls used were tuned regularization, a test set used once and bootstrap intervals.

![Figure 3. Learning curve: validation AUC flattens as training data grow.](../images/05_learning_curve.png){width=45%}

* **False negatives and false positives:** see section 5.
* **Historical data:** 1989 to 1994, five US teaching hospitals. Practice, patients and documentation have changed.
* **Coarse sensitive attributes:** self-reported race and income categories; small groups cannot be assessed.

## 6.2 Explainability

SHAP (Lundberg & Lee, 2017) gives each feature a signed contribution to each patient's predicted risk; the tree-based variant computes these contributions exactly (Lundberg et al., 2020). LIME fits a simple local model around one patient (Ribeiro et al., 2016). Partial dependence (Friedman, 2001) with individual conditional expectation (ICE) curves (Goldstein et al., 2015) shows how predictions change with a single feature. The model explained is the tuned LightGBM.

The biggest drivers are the coma score and whether the patient-reported daily-living score was missing (almost tied, SHAP importance 0.312 and 0.305), then age, cancer status, the calibrated daily-living score, hospital day at entry, creatinine and number of comorbidities (Figure 4). Directions are medically sensible: deeper coma, older age, metastatic cancer and impaired kidney function raise predicted risk.

![Figure 4. SHAP summary for the LightGBM model on the test set.](../images/05_shap_beeswarm.png){width=60%}

**Caution.** One of the two largest drivers is a missing-data flag. The score is patient-reported, so it is probably blank when the patient was too ill to answer. It is real information in this dataset but reflects how data were collected in 1989 to 1994, and it must be re-checked before any real use.

For three individual test patients, SHAP and LIME name overlapping drivers (the coma score and the missing-ADL flag every time, and age for all three). LIME presents threshold rules and SHAP signed contributions, so the wording differs but the story is consistent. SHAP is exact for tree models and is used as the main explanation; LIME is random and approximate and serves as a cross-check. The third patient died despite a predicted risk of only about 9%, which shows that the model is a risk estimate, not a verdict.

Partial dependence shows predicted risk rising steadily with coma score and with age (a visible step near 60 to 62 years), and with hospital day at entry before leveling off. Albumin has a small step near 4 g/dL. The ICE lines are nearly parallel, so each feature has a similar effect for different patients. Partial dependence describes the model, not cause and effect.

## 6.3 Fairness audit

Race, income and education were not predictors, but leaving them out does not guarantee fair behavior (other variables can act as proxies and base rates differ), so outcomes were measured by group (Hardt et al., 2016; Obermeyer et al., 2019). Test-set subgroups are small (only 16 Asian and 21 "other" patients), so the audit uses out-of-fold predictions for all 9,105 patients: each patient is scored by a model that never saw them, using the tuned settings. The measures are AUC, calibration gap (average predicted risk minus actual death rate) and, when the top 20% are flagged, the flag rate, true-positive rate (TPR) and false-positive rate. A TPR gap is the equal-opportunity gap (Hardt et al., 2016).

* **Sex:** essentially equal (AUC 0.780 versus 0.775, calibration gap under 0.01, TPR 0.364 versus 0.343).
* **Race:** calibration is excellent for every group (gap under 0.01). AUC is higher for Black patients (0.809, n = 1,391) than for white patients (0.770), and TPR differs by 0.04 (0.381 versus 0.345). Asian, Hispanic and other patients had to be pooled because each group is too small, so conclusions for them are weak.
* **Income:** calibration is good except for the highest-income group (above $50k, n = 684), where risk is over-predicted by 4 percentage points (46% predicted versus 42% actual). TPR ranges from 0.32 to 0.40.
* **Age:** AUC is similar across bands (0.76 to 0.79) and calibration is good, but TPR rises from 0.30 (50 or younger) to 0.40 (over 75), because older patients truly have a higher death rate (39% versus 53%) and so more of them land in the top 20%.

![Figure 5. Fairness measures by group (out-of-fold predictions, 9,105 patients).](../images/05_fairness_groups.png){width=100%}

The probabilities are well calibrated for all groups, which is the property that matters most for a risk estimate. The remaining TPR differences mostly follow differences in real risk rather than a model that is less accurate for a group, but they still deserve attention.

**Proxy information.** The allowed features can predict race (Black versus others) with AUC 0.66 and low income with AUC 0.67, so proxy information exists. Even so, adding race, income and education directly changes CV AUC by only 0.0002, so excluding them costs nothing in accuracy. Fairness therefore rests on the group results, not on the assumption that leaving out a column makes the model fair.

**Mitigation experiment.** A post-processing fix chooses a separate cut-off for each age band so that every band has the same TPR (equal opportunity; Hardt et al., 2016), with cut-offs chosen on one half of the patients and evaluated on the other. It shrinks the TPR gap (about 0.115 to 0.073) with little effect on the false-positive gap and an unchanged overall flag rate of about 21%. Most of the improvement comes from raising the bar for the oldest group (cut-off about 0.695 to about 0.734; TPR about 0.41 to 0.35), so the fix mainly reviews fewer patients over 75 who are genuinely at high risk. The estimates are also noisy. **Recommendation:** do not apply this automatically. Because calibration is already good in every age band, one cut-off that reflects true risk is clinically defensible. A better design is one risk scale, regular group reporting and capacity-based thresholds chosen by clinicians.

## 6.4 Human oversight

* Treat the model as decision support. High-risk alerts should follow a documented review and escalation process, and the model must never be the basis for limiting treatment.
* Maintain correction routes, access controls, audit logs, and monitoring of calibration and flag rates by group.
* **Explainability:** drivers are medically plausible; SHAP, LIME and PDP/ICE agree; one driver (the missing daily-living score) reflects data collection and needs scrutiny.
* **Fairness:** well calibrated for sex, race groups and age bands; one mild over-prediction for the highest-income group; flag rates differ by age mostly because real risk differs; small groups cannot be assessed reliably.

# 7. Deployment, MLOps and reproducibility (Steps 7 and 8)

**Reproducibility.** All code, notebooks, saved models and configuration are in the repository. `python -m src.train --params-json models/best_params.json` refits the saved models with the stored settings (under a minute), and the notebooks regenerate every figure. The Colab notebook runs end to end with `SEED = 42` and `N_ITER = 30` (about 25 minutes on the free CPU tier) using scikit-learn 1.7.2, LightGBM 4.6, XGBoost 3.3, SHAP 0.54 and Python 3.13; other library versions can move results in the third decimal.

**Local API.** A FastAPI service (Ramírez, 2018; `app/api.py`, run with `uvicorn app.api:app --port 8000`) serves the saved LightGBM pipeline through three endpoints: `GET /health`, `GET /model-info` (model, input features, test metrics, benchmark and disclaimer) and `POST /predict`. `/predict` takes the day-3 fields and returns the estimated 180-day risk, the eight largest SHAP drivers with their direction, the list of fields that were not supplied, and an advisory-only notice. Requests are validated against clinical ranges, so out-of-range values, unknown categories and unknown fields are rejected with HTTP 422 before they reach the model. Race, income and education are not accepted, because they are not predictors. A Streamlit demo (`app/app.py`) offers the same scoring through sliders and a SHAP chart for people who prefer a page to an API.

![Figure 6. The interactive page FastAPI generates for the service (`/docs`): three endpoints and their schemas.](../docs/demo/api_docs.png){width=75%}

**Testing and quality.** Fourteen automated tests (pytest) check the endpoints, the advisory notice, input validation, that the risk estimate rises sensibly from the lower-risk to the higher-risk example, and that the saved model reproduces the reported held-out ROC-AUC (0.785) with no leakage or sensitive column among the 26 inputs. The code passes the ruff linter. A GitHub Actions workflow that runs both checks on every push is provided in `docs/ci_workflow.yml`.

**Packaging and tracking.** A Dockerfile packages the API with pinned requirements; it was written but not built in the development environment, so it should be built once before use. Optional MLflow tracking (`python -m src.tracking`) logs each model's tuned parameters, cross-validated and test metrics and model file as experiment runs.

**Versioning, rollback and monitoring.** Code and model files are versioned together in Git; a release is a tagged commit that passes the tests, and rollback means redeploying the previous tag (the saved model is a complete pipeline, so nothing else changes). `docs/DEPLOYMENT.md` sets out a monitoring plan: calibration overall and by sex, race group, age band and income (monthly, alert above a 0.05 gap); ROC-AUC on recent cases (quarterly, alert below 0.75); flag rate by group (weekly); input drift, especially the missing rate of the daily-living score, which is both a top driver and a data-collection signal; API errors and latency; and clinical use such as overrides and time to a goals-of-care conversation. Every request would be written to an access-controlled audit log with the model version.

The service is a research demonstration for a model that has not been clinically validated. Real use would need the steps in section 9 and clinical, privacy and governance sign-off.

# 8. GenAI agent and use of AI tools (Step 9)

**What was built.** An n8n workflow (n8n GmbH, n.d.) puts a chat interface in front of the API. A user describes a case in plain language; an AI agent extracts the day-3 fields, asks for any required field that is missing, calls the `/predict` endpoint through an HTTP tool, and explains the result: the estimated 180-day risk, how it compares with the study average of 46.8%, the main drivers and the advisory notice. A second tool calls `/model-info` so that the agent can answer questions about the model. The language model only reads and writes text; every number comes from the validated LightGBM service, so the agent adds a convenient interface and no extra predictive claim.

**Why a local Ollama model.** The agent uses `qwen2.5:7b` (Qwen Team, 2024) run on the author's own computer through Ollama (Ollama, n.d.), with a 4.7 GB download and 16 GB of memory. This was chosen for four reasons. (1) *Privacy:* free-text case descriptions can look like patient information, and a local model means that nothing is sent to an outside service. (2) *No account, key or cost:* anyone can reproduce the demonstration, and no API key has to be created, stored or accidentally published. (3) *The task is small:* the model extracts fields and phrases an explanation but does not predict, so a small open model that supports tool calling is enough. (4) *Repeatability:* an open-weight model at temperature 0 behaves the same from run to run, unlike a hosted model that can change without notice. The cost of this choice is capability, as the testing below shows.

**Guardrails.** The agent's instructions require that it (a) take numbers only from the API response and never compute or adjust risk, (b) extract only values the user stated and ask for missing required fields without demanding optional ones, (c) list the exact values it sent so that the user can check them, (d) attach the advisory notice to every estimate, and (e) refuse to recommend limiting treatment, to present a prognosis as fact, or to use race, income or education. Independently of the language model, the API rejects out-of-range or unknown values with HTTP 422, so a wrongly extracted value cannot silently reach the model.

**Testing.** The agent was tested with its real instructions against the real model and API (and the high-risk case also through n8n's chat endpoint).

| Case | Result |
|---|---|
| Complete high-risk patient (all 11 required fields) | Fields extracted correctly; risk 88.4%, identical to calling the API directly; drivers and notice shown |
| Complete COPD patient with creatinine 4.0 | Correct; risk 20.4%; creatinine reported as raising the estimate; values sent listed |
| Complete colon-cancer patient | Called correctly, but "colon cancer (not metastatic)" was mapped to `ca: no`, which is arguable |
| Incomplete description ("65 year old man with sepsis, no cancer") | Weak: the 7B model filled unstated fields with 0; the API rejected them (HTTP 422) and the agent reported the rejection and the values sent |

Four versions of the instructions were tried. Each change that fixed one failure caused another, which shows that a small model is sensitive to wording, so the best version was frozen and its limits documented rather than tuned further. Two integration faults were found and fixed in n8n 2.50: the name `localhost` resolved to an IPv6 address on which Ollama does not listen (fixed by using `127.0.0.1`), and the HTTP tool nodes did not run under the newest agent node version (fixed by using agent version 2.2).

**Assessment.** The agent is adequate to demonstrate the idea on complete case descriptions. It is not reliable on incomplete or ambiguous text, and the chat page has no login, so it must stay on the local machine. A larger model (for example a bigger Ollama model) or a fixed pipeline of extract, check that all required fields are present, then call the API would be the next step, together with clinical review of the wording.

**Use of AI tools in this project.** An AI coding assistant, Claude Code (Anthropic), was used to help improve the model and to build the deployment, in particular **Step 8 (FastAPI service, tests, Streamlit demo, Docker and MLflow files) and Step 9 (the n8n agent with a local Ollama model)**. It also committed and pushed the project files to the GitHub repository, and helped produce the **demo video**: it wrote the demo guide and narration script and automated the screen capture, and **the narration uses an AI-generated voice** (an open-source neural text-to-speech voice, Kokoro, a blend of its "Liam" and "Puck" voices, run locally). For the model, it assisted with drafting and debugging the pipeline, designing the cross-validated tuning, the leakage experiments and the calibration, explainability and fairness analyses. The author chose the dataset and problem, directed each step, reviewed the outputs and is responsible for the results; **the narration script was evaluated by the author before the deployment was finalised and before the demo video was produced.** Output from the assistant was checked rather than trusted: reported metrics were compared with the saved files, 14 automated tests verify the service and reproduce the held-out ROC-AUC, leakage and fairness claims were tested by experiment, and references were checked against publishers' records. No patient-level or personal data was sent to any outside service, and the local model runs offline. The full statement is in `docs/GENAI_USE.md` in the repository.

# 9. Limitations and next steps

The data are from 1989 to 1994 at five US teaching hospitals; practice and patients have changed. Race and income are coarse categories. The model matches a 30-year-old benchmark and has not been clinically validated or prospectively tested. Before any use it would need revalidation and recalibration on recent local data, a replacement or review of the missing-data signal, a threshold set on validation data from review capacity and costs, monitoring of calibration by group, and a clinician-supervised silent pilot. The model must never be used to limit treatment. These results demonstrate a method, not clinical readiness.

# References

::: {custom-style="Reference"}
Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281-305. https://jmlr.org/papers/v13/bergstra12a.html

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32. https://doi.org/10.1023/A:1010933404324

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1-3. https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321-357. https://doi.org/10.1613/jair.953

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785-794). ACM. https://doi.org/10.1145/2939672.2939785

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189-1232. https://doi.org/10.1214/aos/1013203451

Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2015). Peeking inside the black box: Visualizing statistical learning with plots of individual conditional expectation. *Journal of Computational and Graphical Statistics, 24*(1), 44-65. https://doi.org/10.1080/10618600.2014.907095

Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *Advances in Neural Information Processing Systems, 29*, 3315-3323.

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15. https://doi.org/10.1145/2382577.2382579

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*, 3146-3154.

Knaus, W. A., Harrell, F. E., Jr., Lynn, J., Goldman, L., Phillips, R. S., Connors, A. F., Jr., Dawson, N. V., Fulkerson, W. J., Jr., Califf, R. M., Desbiens, N., Layde, P., Oye, R. K., Bellamy, P. E., Hakim, R. B., & Wagner, D. P. (1995). The SUPPORT prognostic model: Objective estimates of survival for seriously ill hospitalized adults. *Annals of Internal Medicine, 122*(3), 191-203. https://doi.org/10.7326/0003-4819-122-3-199502010-00007

Little, R. J. A., & Rubin, D. B. (2019). *Statistical analysis with missing data* (3rd ed.). Wiley. https://doi.org/10.1002/9781119482260

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56-67. https://doi.org/10.1038/s42256-019-0138-9

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*, 4765-4774.

n8n GmbH. (n.d.). *n8n: Workflow automation* [Computer software]. https://n8n.io

Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. In *Proceedings of the Twenty-Ninth AAAI Conference on Artificial Intelligence* (pp. 2901-2907). AAAI Press. https://doi.org/10.1609/aaai.v29i1.9602

Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. *Science, 366*(6464), 447-453. https://doi.org/10.1126/science.aax2342

Ollama. (n.d.). *Ollama* [Computer software]. https://ollama.com

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.

Qwen Team. (2024). *Qwen2.5 technical report*. arXiv. https://arxiv.org/abs/2412.15115

Ramírez, S. (2018). *FastAPI* [Computer software]. https://fastapi.tiangolo.com

Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1135-1144). ACM. https://doi.org/10.1145/2939672.2939778

SUPPORT Principal Investigators. (1995). A controlled trial to improve care for seriously ill hospitalized patients: The Study to Understand Prognoses and Preferences for Outcomes and Risks of Treatments (SUPPORT). *JAMA, 274*(20), 1591-1598. https://doi.org/10.1001/jama.274.20.1591

Vanderbilt University Department of Biostatistics. (n.d.). *Vanderbilt biostatistics datasets: SUPPORT2* [Data set]. https://hbiostat.org/data

:::
