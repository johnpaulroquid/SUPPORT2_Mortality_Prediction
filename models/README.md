# models

Saved models and results for the SUPPORT2 mortality model.

| File | What it is |
|---|---|
| `lightgbm.joblib`, `xgboost.joblib`, `random_forest.joblib`, `logistic_regression.joblib`, `mlp.joblib`, `baseline_prior.joblib` | Fitted scikit-learn pipelines (preprocessing + model), refitted with `python -m src.train --params-json models/best_params.json` |
| `best_params.json`, `model_config.json` | Tuned settings (from the Colab run, `SEED = 42`, `N_ITER = 30`), seed, library versions and feature list |
| `metrics.csv` | Results of the **Google Colab run, which is the reference for all reported numbers**: cross-validated and held-out test metrics for every model. AUCs are given to 4 decimals and the other metrics to 3 decimals, as printed by the Colab notebook; `fit_seconds` is the tuning and fitting time on Colab's free CPU. `cv_pr_auc` and `cv_brier` are not printed in Colab and come from the local refit |
| `test_predictions.csv` | Held-out test probabilities for every model. The XGBoost and random-forest columns are the predictions of the **Colab run** (rounded to 5 decimals), so ROC curves and the benchmark comparison in the notebooks reproduce Colab; the other columns come from the local refit and agree with Colab |
| `train_log.txt` | Log of the local refit |

**How the local refit relates to Colab.** LightGBM (the model used for the report, the API and the decks), logistic regression, the neural network and the baseline reproduce the Colab results exactly at the reported precision (LightGBM test ROC-AUC 0.7853, precision 0.708, recall 0.664, top-20% precision 0.854). The saved XGBoost and random-forest model files (`*.joblib`) are local refits with the same tuned settings as Colab (the settings are identical), but different library builds give slightly different trees: test ROC-AUC 0.7853 versus 0.7854 for XGBoost and 0.7825 versus 0.7826 for random forest, and the precision of their top-20% lists differs by up to 0.017. These two files are not used by the report, the decks or the API. Their Colab predictions are stored in `test_predictions.csv` and their Colab metrics in `metrics.csv`; where the two differ, the notebooks, the report and the decks follow Colab. `tests/test_model.py` checks that the saved LightGBM model reproduces `metrics.csv` within 0.002.
