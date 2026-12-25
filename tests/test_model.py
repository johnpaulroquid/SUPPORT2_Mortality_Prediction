"""The saved model must reproduce the reported held-out result."""
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config as C
from src import serving


def test_saved_model_reproduces_reported_test_auc():
    test = pd.read_csv(C.PROCESSED_DIR / "test.csv", index_col="row")
    pipe, _ = serving.load_model()
    auc = roc_auc_score(test[C.TARGET], pipe.predict_proba(test[C.BASE_FEATURES])[:, 1])
    assert abs(auc - serving.model_metrics()["test_roc_auc"]) < 0.002
    assert 0.78 < auc < 0.79


def test_no_leakage_or_sensitive_columns_in_inputs():
    banned = set(C.LEAKAGE_COLS) | set(C.SENSITIVE_COLS)
    assert not banned & set(C.BASE_FEATURES)
    assert len(C.BASE_FEATURES) == 26
