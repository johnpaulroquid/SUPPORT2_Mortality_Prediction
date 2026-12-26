import sys; sys.path.insert(0, "scripts")
from nbhelpers import md, code, write, SETUP
import json, pathlib
DEC = json.loads(pathlib.Path("scripts/nb03_decisions.json").read_text()) if pathlib.Path("scripts/nb03_decisions.json").exists() else {}
def d(k): return md(DEC.get(k, "*(interpretation added after the results were checked)*"))

cells = [md("""
# SUPPORT2 capstone, Step 4: tuned models and evaluation

Six models are compared, each trained inside the same preprocessing pipeline (`src/features.py`), tuned with `RandomizedSearchCV` (30 random configurations, 5-fold stratified cross-validation, ROC-AUC as the selection metric) on the **training set only**. The held-out **test set** (20%) is scored once, here.

Models: a majority-class baseline, logistic regression, random forest, XGBoost, LightGBM and a small neural network (MLP). All results come from `python -m src.train --params-json models/best_params.json`, which saved the models, `models/metrics.csv`, `models/test_predictions.csv` and `models/model_config.json`.
"""),
code(SETUP + '''
import json, joblib
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from src import evaluate as E

train, test = data.load_processed()
X_te, y_te = data.xy(test)
m = pd.read_csv(C.MODELS_DIR / "metrics.csv").set_index("model")
pred = pd.read_csv(C.MODELS_DIR / "test_predictions.csv", index_col="row")
assert (pred.index == X_te.index).all()
cfg = json.load(open(C.MODELS_DIR / "model_config.json"))
order = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp", "baseline_prior"]
colors = dict(zip(order, ["#4c72b0", "#55a868", "#dd8452", "#c0504d", "#8172b2", "#999999"]))
print("test rows:", len(y_te), "| positive rate: %.3f" % y_te.mean(), "| library versions:", cfg["_run"].get("versions"))
'''),

md("""
## 4.1 Search spaces and best settings
"""),
code("""
rows = [{"model": k, "configs tried": v["n_iter"], "best settings": ", ".join(f"{p.replace('clf__', '')}={round(x, 4) if isinstance(x, float) else x}" for p, x in v["best_params"].items())}
        for k, v in cfg.items() if k != "_run"]
pd.DataFrame(rows).set_index("model")
"""),

md("""
## 4.2 Cross-validation versus test results
Cross-validation (CV) results are from the training set; test results are on patients the models never saw. The 95% interval for test AUC comes from 1,000 bootstrap resamples of the test set.
"""),
code("""
cols = ["cv_roc_auc", "cv_roc_auc_sd", "test_roc_auc", "test_roc_auc_lo", "test_roc_auc_hi", "cv_pr_auc", "test_pr_auc", "cv_brier", "test_brier"]
tbl = m.loc[order, cols].round(4)
tbl["AUC gap (test - CV)"] = (tbl.test_roc_auc - tbl.cv_roc_auc).round(4)
tbl
"""),
code("""
cols2 = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_precision_top20", "test_recall_top20"]
m.loc[order, cols2].round(3).rename(columns=lambda c: c.replace("test_", "").replace("_top20", " (top 20% risk)"))
"""),
d("dec_table"),

md("""
## 4.3 ROC, precision-recall and calibration curves
"""),
code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
for k in order[:-1]:
    fpr, tpr, _ = roc_curve(y_te, pred[k]); axes[0].plot(fpr, tpr, color=colors[k], label=f"{k} ({m.loc[k, 'test_roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(y_te, pred[k]); axes[1].plot(rc, pr, color=colors[k], label=k)
    fo, mp = calibration_curve(y_te, pred[k], n_bins=10, strategy="quantile"); axes[2].plot(mp, fo, "o-", color=colors[k], label=k, ms=4)
sup = 1 - test.bench_surv6m
mk = sup.notna()
fpr, tpr, _ = roc_curve(y_te[mk], sup[mk]); axes[0].plot(fpr, tpr, "k--", label=f"SUPPORT model ({roc_auc_score(y_te[mk], sup[mk]):.3f})")
axes[0].plot([0, 1], [0, 1], ":", color="grey"); axes[0].set_xlabel("false positive rate"); axes[0].set_ylabel("true positive rate"); axes[0].set_title("ROC curves (test set)"); axes[0].legend(fontsize=8)
axes[1].axhline(y_te.mean(), ls=":", color="grey"); axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision"); axes[1].set_title("Precision-recall curves"); axes[1].legend(fontsize=8)
axes[2].plot([0, 1], [0, 1], ":", color="grey"); axes[2].set_xlabel("mean predicted probability"); axes[2].set_ylabel("observed death rate"); axes[2].set_title("Calibration (10 quantile bins)"); axes[2].legend(fontsize=8)
fig.tight_layout(); save(fig, "04_roc_pr_calibration"); plt.show()
cal = pd.DataFrame({k: {"Brier": brier_score_loss(y_te, pred[k]),
                        "ECE (10 bins)": E.expected_calibration_error(y_te, pred[k])} for k in order}).T.round(4)
cal
"""),
d("dec_curves"),

md("""
## 4.4 Comparison with the SUPPORT model benchmark
The original SUPPORT prognostic model (Knaus et al., 1995) used the same day-3 information plus its own physiology score, which is excluded from our predictors. Its 6-month survival estimate is the benchmark. A paired bootstrap on the same test patients tests whether the AUC difference is bigger than chance.
"""),
code("""
mk = test.bench_surv6m.notna().values
yb = y_te.values[mk]; pb = (1 - test.bench_surv6m.values[mk])
rows = []
for k in order[1:-1]:
    diff, (lo, hi) = E.paired_bootstrap_diff(yb, pred[k].values[mk], pb)
    rows.append({"model": k, "model AUC": roc_auc_score(yb, pred[k].values[mk]), "SUPPORT AUC": roc_auc_score(yb, pb),
                 "difference": diff, "95% CI low": lo, "95% CI high": hi,
                 "interval excludes 0": (lo > 0) or (hi < 0)})
bench = pd.DataFrame(rows).set_index("model").round(4); bench
"""),
code("""
# Does a model beat logistic regression, and do the top models differ from each other? (paired bootstrap on the full test set)
pairs = [("lightgbm", "logistic_regression"), ("xgboost", "logistic_regression"), ("random_forest", "logistic_regression"),
         ("mlp", "logistic_regression"), ("lightgbm", "xgboost"), ("lightgbm", "random_forest")]
rows = []
for a, b in pairs:
    diff, (lo, hi) = E.paired_bootstrap_diff(y_te.values, pred[a].values, pred[b].values)
    rows.append({"A": a, "B": b, "AUC(A) - AUC(B)": diff, "95% CI low": lo, "95% CI high": hi, "interval excludes 0": (lo > 0) or (hi < 0)})
pd.DataFrame(rows).set_index(["A", "B"]).round(4)
"""),
d("dec_bench"),

md("""
## 4.5 Operating points: thresholds and top-risk review
A hospital cannot act on a probability alone; it needs a rule. Two views are given for the best model (chosen by CV AUC, not by looking at the test set):

* **Threshold view:** precision and recall if everyone with predicted risk above a threshold is flagged.
* **Review-capacity view:** precision and recall if the team reviews only the top 10%, 20% or 30% highest-risk patients.
"""),
code("""
best = m.loc[order[:-1], "cv_roc_auc"].idxmax(); print("Best model by cross-validated AUC:", best)
p = pred[best].values
rows = []
for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    s = E.metrics_at_threshold(y_te.values, p, t); rows.append({"threshold": t, "flagged (%)": (p >= t).mean() * 100, **{k: s[k] for k in ["precision", "recall", "f1"]}})
pd.DataFrame(rows).set_index("threshold").round(3)
"""),
code("""
rows = []
for f in [0.1, 0.2, 0.3, 0.5]:
    s = E.top_fraction_stats(y_te.values, p, f); rows.append({"review top": f"{int(f * 100)}%", **s})
topk = pd.DataFrame(rows).set_index("review top"); print("Base rate of death within 180 days: %.3f" % y_te.mean()); topk.round(3)
"""),
d("dec_operating"),

md("""
## 4.6 Saved artefacts and reproducibility
"""),
code("""
import sklearn, xgboost, lightgbm
print("Saved models:", sorted(p.name for p in C.MODELS_DIR.glob("*.joblib")))
print("Config file :", "models/model_config.json (best settings, library versions, seed %d)" % C.SEED)
# Reload the best model from disk and confirm it reproduces the stored test AUC exactly
reloaded = joblib.load(C.MODELS_DIR / f"{best}.joblib")
auc_reload = roc_auc_score(y_te, reloaded.predict_proba(X_te)[:, 1])
print(f"{best}: AUC from reloaded model = {auc_reload:.4f}; stored = {m.loc[best, 'test_roc_auc']:.4f}")
assert abs(auc_reload - m.loc[best, "test_roc_auc"]) < 5e-4  # stored values are the Colab run's, given to 4 decimals
"""),
d("dec_final"),
]
write(cells, "notebooks/03_modeling.ipynb")
