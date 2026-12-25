"""Tune every model with cross-validation on the training set, then score the held-out test set.

Run from the project root:  python -m src.train [--n-iter 30] [--normal-fill] [--params-json best_params.json]

--params-json refits every model with fixed settings (a JSON file {model: {"clf__param": value}})
instead of searching, for example the settings chosen by the Colab notebook run.
"""
import argparse
import json
import platform
import time

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from . import config as C
from .data import load_processed, save_processed, xy
from .evaluate import bootstrap_ci, evaluate
from .models import model_zoo


def _native(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, tuple):
        return list(v)
    return v


def main(n_iter=30, normal_fill=False, n_jobs=-1, params_json=None):
    fixed = json.loads(open(params_json).read()) if params_json else None
    if not (C.PROCESSED_DIR / "train.csv").exists():
        save_processed()
    train, test = load_processed()
    X_tr, y_tr = xy(train)
    X_te, y_te = xy(test)
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "neg_brier": "neg_brier_score"}

    C.MODELS_DIR.mkdir(exist_ok=True)
    rows, cfg, preds = [], {}, {}
    for name, (pipe, space) in model_zoo(normal_fill).items():
        t0 = time.time()
        if space and fixed is not None:
            from sklearn.base import clone
            from sklearn.model_selection import cross_validate
            best = clone(pipe).set_params(**fixed[name]).fit(X_tr, y_tr)
            r = cross_validate(clone(pipe).set_params(**fixed[name]), X_tr, y_tr, cv=cv, scoring=scoring)
            cv_row = {"cv_roc_auc": r["test_roc_auc"].mean(), "cv_roc_auc_sd": r["test_roc_auc"].std(),
                      "cv_pr_auc": r["test_pr_auc"].mean(), "cv_brier": -r["test_neg_brier"].mean()}
            params = {k: _native(v) for k, v in fixed[name].items()}
        elif space:
            search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring=scoring, refit="roc_auc",
                                        cv=cv, n_jobs=n_jobs, random_state=C.SEED, error_score="raise")
            search.fit(X_tr, y_tr)
            best, i = search.best_estimator_, search.best_index_
            res = search.cv_results_
            cv_row = {"cv_roc_auc": res["mean_test_roc_auc"][i], "cv_roc_auc_sd": res["std_test_roc_auc"][i],
                      "cv_pr_auc": res["mean_test_pr_auc"][i], "cv_brier": -res["mean_test_neg_brier"][i]}
            params = {k: _native(v) for k, v in search.best_params_.items()}
        else:
            from sklearn.model_selection import cross_validate
            best = pipe.fit(X_tr, y_tr)
            r = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring)
            cv_row = {"cv_roc_auc": r["test_roc_auc"].mean(), "cv_roc_auc_sd": r["test_roc_auc"].std(),
                      "cv_pr_auc": r["test_pr_auc"].mean(), "cv_brier": -r["test_neg_brier"].mean()}
            params = {}
        p = best.predict_proba(X_te)[:, 1]
        preds[name] = p
        m = evaluate(y_te, p)
        lo, hi = bootstrap_ci(y_te, p)
        row = {"model": name, **cv_row, **{f"test_{k}": v for k, v in m.items()},
               "test_roc_auc_lo": lo, "test_roc_auc_hi": hi, "fit_seconds": time.time() - t0}
        rows.append(row)
        cfg[name] = {"best_params": params, "n_iter": n_iter if space else 0}
        joblib.dump(best, C.MODELS_DIR / f"{name}.joblib")
        print(f"{name:20s} CV AUC {cv_row['cv_roc_auc']:.4f}  test AUC {m['roc_auc']:.4f}  ({time.time()-t0:.0f}s)")

    res = pd.DataFrame(rows).sort_values("test_roc_auc", ascending=False)
    res.to_csv(C.MODELS_DIR / "metrics.csv", index=False)
    pd.DataFrame(preds, index=X_te.index).to_csv(C.MODELS_DIR / "test_predictions.csv")
    cfg["_run"] = {"seed": C.SEED, "cv_folds": 5, "n_iter": n_iter, "normal_fill": normal_fill,
                   "settings_source": params_json or "RandomizedSearchCV",
                   "train_rows": len(train), "test_rows": len(test), "target": C.TARGET,
                   "horizon_days": C.HORIZON_DAYS, "features": C.BASE_FEATURES,
                   "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                                "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
                                "pandas": pd.__version__, "numpy": np.__version__}}
    (C.MODELS_DIR / "model_config.json").write_text(json.dumps(cfg, indent=2, default=_native))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter", type=int, default=30)
    ap.add_argument("--normal-fill", action="store_true")
    ap.add_argument("--params-json", default=None, help="refit with fixed settings from this JSON file instead of searching")
    ap.add_argument("--mlflow", action="store_true", help="log the run to a local MLflow store (mlflow.db) after training")
    a = ap.parse_args()
    main(a.n_iter, a.normal_fill, params_json=a.params_json)
    if a.mlflow:
        from src.tracking import log_saved_models
        print("MLflow run id:", log_saved_models())
