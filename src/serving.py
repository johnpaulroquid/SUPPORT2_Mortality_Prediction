"""Scoring logic shared by the API and the tests: load the saved LightGBM pipeline and explain one patient."""
from __future__ import annotations

import json
import warnings
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap

from src import config as C

warnings.filterwarnings("ignore")

DISCLAIMER = ("Research demonstration built on the SUPPORT2 dataset (1989-1994, five US hospitals). "
              "Not clinically validated. Advisory only: it must never be used to make or limit treatment decisions.")
STUDY_BASE_RATE = 0.468


@lru_cache(maxsize=1)
def load_model():
    pipe = joblib.load(C.MODELS_DIR / "lightgbm.joblib")
    return pipe, shap.TreeExplainer(pipe[-1])


@lru_cache(maxsize=1)
def model_metrics() -> dict:
    m = pd.read_csv(C.MODELS_DIR / "metrics.csv").set_index("model").loc["lightgbm"]
    return {k: float(m[k]) for k in ("cv_roc_auc", "test_roc_auc", "test_roc_auc_lo", "test_roc_auc_hi", "test_brier")}


def to_frame(record: dict) -> pd.DataFrame:
    """One patient as a one-row frame in the training column order; unsupplied fields stay missing."""
    row = {c: np.nan for c in C.BASE_FEATURES}
    row.update({k: v for k, v in record.items() if k in row and v is not None})
    return pd.DataFrame([row])[C.BASE_FEATURES]


def score(record: dict, top_k: int = 8) -> dict:
    pipe, explainer = load_model()
    X = to_frame(record)
    p = float(pipe.predict_proba(X)[0, 1])
    Z = pipe[:-1].transform(X)
    sv = explainer(Z)
    vals = sv.values[0] if sv.values.ndim == 2 else sv.values[0, :, 1]
    s = pd.Series(vals, index=Z.columns)
    top = s.reindex(s.abs().sort_values(ascending=False).index[:top_k])
    return {
        "risk_180d": round(p, 4),
        "study_average_risk": STUDY_BASE_RATE,
        "band": "higher than the study average" if p > STUDY_BASE_RATE else "lower than or near the study average",
        "top_drivers": [{"feature": f, "effect_log_odds": round(float(v), 4),
                         "direction": "raises estimate" if v > 0 else "lowers estimate"} for f, v in top.items()],
        "missing_fields": [c for c in C.BASE_FEATURES if pd.isna(X.at[0, c])],
        "disclaimer": DISCLAIMER,
    }


def model_info() -> dict:
    cfg = json.loads((C.MODELS_DIR / "model_config.json").read_text())
    return {"model": "lightgbm", "target": "death within 180 days of study entry (died_180d)",
            "n_input_features": len(C.BASE_FEATURES), "input_features": C.BASE_FEATURES,
            "metrics": model_metrics(), "benchmark_support_model_auc": 0.790,
            "tuning": {"seed": C.SEED, "n_iter": cfg["lightgbm"].get("n_iter")},
            "data": "SUPPORT2, 9,105 patients, 1989-1994 (hbiostat.org/data)", "disclaimer": DISCLAIMER}
