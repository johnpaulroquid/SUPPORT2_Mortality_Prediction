---
title: "Predicting 180-Day Mortality in Seriously Ill Hospitalized Adults: SUPPORT2 Capstone Report"
subtitle: "PG Diploma in AI and ML, Pillar 5 Capstone"
---

# 1. Summary

This project builds and evaluates a model that estimates the probability that a seriously ill adult dies within 180 days, using only information available by study day 3 of the hospital stay. The intended use is decision support: helping palliative-care and goals-of-care teams decide whom to see first. The best model, a tuned LightGBM classifier, reaches a held-out ROC-AUC of 0.785 (95% CI 0.765 to 0.806) and a Brier score of 0.188. This matches, but does not beat, the original 1995 SUPPORT prognostic model (AUC 0.790 on the same patients; the difference is not statistically significant). Predictions are well calibrated across sex, race groups and age bands. The data are historical (1989 to 1994), so the results demonstrate a method and are not evidence of clinical readiness.

# 2. Problem framing (Step 1)

**Question.** Using only day-3 information, what is the chance that a patient dies within 180 days?

**Task.** Binary classification that outputs a probability. Target: `death == 1` and `d_time <= 180`. There are 4,265 positives among 9,105 patients (46.8%). Every survivor was followed for at least 344 days, so no label is censored.

**Technical metrics.** ROC-AUC (primary), PR-AUC, Brier score, calibration curves, and precision and recall among the top 20% highest-risk patients (matching a review team with limited capacity).

**Business KPIs (to be measured in a pilot, not claimed here).** Share of patients who die that are reviewed early; precision of reviews; time to a documented goals-of-care conversation; non-beneficial intensive treatment near end of life; clinician alert burden; clinician trust and equity of performance across groups.

# 3. Data (Step 2)

The data come from the SUPPORT2 table: 9,105 seriously ill adults at five US medical centers, 1989 to 1994. Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics (also available from the UCI repository). The raw table has 47 columns and no duplicate rows.

**Leakage control.** Seventeen columns were excluded because they are outcomes, are only known after day 3, or already contain a prognosis: death, d_time, hospdead, slos, sfdm2, charges, totcst, totmcst, avtisst, dnr, dnrday, prg2m, prg6m, surv2m, surv6m, aps and sps. The redundant `dzclass` column was dropped. Race, income and education were kept out of the predictors and reserved for the fairness audit. This leaves 26 predictors. In a deliberate test, adding the excluded columns raised cross-validated AUC from 0.774 to between 0.796 and 0.840, which shows why the exclusions matter.

**Missing values and outliers.** Several measurements are missing in large shares of patients (patient-reported daily-living score 62%, urine output 53%, glucose 49%, BUN 48%, albumin 37%). A value of exactly 0 for blood pressure, heart rate, respiratory rate, white cell count and glucose is not physiological and was treated as missing. Skewed laboratory values have long tails.

The full variable list, types, units and observed values are in `docs/data_dictionary.csv`.

# 4. Preprocessing and features (Step 3)

All learned transformations are fitted inside a scikit-learn pipeline on training folds only: zeros to missing, log transform of skewed labs, winsorizing at the 0.5th and 99.5th percentiles, median imputation with a missing-value flag for each variable, standardization, and one-hot encoding of sex, disease group and cancer status. Domain features were added: shock index, BUN-to-creatinine ratio, eight clinical threshold flags and their count. The final matrix has 66 columns.

**Ablation (5-fold CV AUC, LightGBM).** Full recipe 0.770; without missing flags 0.761; without domain features 0.770; SUPPORT-style normal-value imputation 0.764. Missing flags clearly help; domain features add interpretability but almost no accuracy. Feature selection by mutual information did not help (30 features lose about 0.01 AUC), and PCA reduced accuracy (logistic regression on 20 components 0.687 versus 0.765), so both were used only for understanding.

# 5. Models and results (Step 4)

Five model families and a prior-probability baseline were tuned with 30-configuration randomized search and 5-fold stratified cross-validation on the training set (80%). The test set (20%) was used once.

| Model | CV AUC | Test AUC | Test 95% CI | Test Brier |
|---|---|---|---|---|
| Baseline (prior) | 0.500 | 0.500 | n/a | 0.249 |
| Logistic regression | 0.765 | 0.768 | 0.748 to 0.788 | 0.195 |
| Random forest | 0.770 | 0.783 | 0.762 to 0.803 | 0.193 |
| XGBoost | 0.773 | 0.785 | 0.765 to 0.806 | 0.187 |
| **LightGBM** | **0.774** | **0.785** | **0.765 to 0.806** | **0.188** |
| Neural network (MLP) | 0.767 | 0.767 | 0.747 to 0.789 | 0.195 |

The three tree-based models are statistically indistinguishable from one another and beat logistic regression by 0.015 to 0.018 AUC. Cross-validation and test results agree closely. Against the SUPPORT model on the same 1,821 test patients, LightGBM is 0.004 AUC lower (interval -0.019 to +0.011), so it matches the benchmark.

**Operating points (LightGBM, test set).** Reviewing the top 10% of patients by predicted risk gives precision 0.91 and recall 0.19; the top 20% gives 0.85 and 0.36; the top 30% gives 0.80 and 0.51 (base rate 0.47).

# 6. Explainability, risks and fairness (Step 5)

**Explainability.** SHAP identifies coma score, whether the patient-reported daily-living score was missing, age, cancer status, daily-living score, hospital day at entry and creatinine as the main drivers. Directions are clinically sensible. LIME names overlapping drivers for individual patients, and partial dependence and ICE plots show smooth, similar effects across patients. The second-largest driver is a missing-data flag, which probably means the patient could not be interviewed. It reflects data collection in the 1990s and should be re-examined before any real use.

**Risks.** Classes are nearly balanced and class weighting changes CV AUC by 0.0001. Leakage was demonstrated by adding forbidden columns (section 3). Random forest overfits the training data (train AUC 0.935 versus test 0.783) but held-out scores agree for every model.

**Fairness.** Using out-of-fold predictions on all 9,105 patients and a top-20% flag rule, calibration gaps are under 0.01 for sex, race groups and age bands. AUC is similar across groups (0.76 to 0.81). The highest-income group is over-predicted by 4 percentage points (46% predicted versus 42% observed). True-positive rates differ by age (0.30 for patients 50 or younger, 0.40 for those over 75) because actual risk differs. The remaining features can predict race with AUC 0.66, so proxy information exists, but adding race, income and education changes AUC by only -0.0002. A group-specific-threshold mitigation narrowed the age TPR gap (0.115 to 0.073) mostly by raising the bar for the oldest patients, so it is not recommended. Asian, Hispanic and other race groups were too small to assess individually.

# 7. Deployment and reproducibility (Step 7)

A Streamlit demo (`app/app.py`) scores a patient, shows the SHAP drivers, and carries a prominent advisory-only warning. All code, notebooks, saved models and configuration are in the repository; `python -m src.train --params-json models/best_params.json` refits the saved models with the stored settings (under a minute) and the notebooks regenerate every figure.

# 8. Limitations and next steps

The data are from 1989 to 1994 at five US teaching hospitals; practice and patients have changed. Race and income are coarse categories. The model matches a 30-year-old benchmark and has not been clinically validated or prospectively tested. Before any use it would need revalidation on recent local data, a replacement or review of the missing-data signal, monitoring of calibration by group, and a clinician-supervised pilot. The model must never be used to limit treatment.

# References

Knaus, W. A., Harrell, F. E., Jr., Lynn, J., Goldman, L., Phillips, R. S., Connors, A. F., Jr., Dawson, N. V., Fulkerson, W. J., Jr., Califf, R. M., Desbiens, N., Layde, P., Oye, R. K., Bellamy, P. E., Hakim, R. B., & Wagner, D. P. (1995). The SUPPORT prognostic model: Objective estimates of survival for seriously ill hospitalized adults. *Annals of Internal Medicine, 122*(3), 191-203.

Vanderbilt University Department of Biostatistics. (n.d.). *Datasets for biostatistics* [Data set]. http://hbiostat.org/data
