"""API tests: responses, input validation and the advisory notice."""
import pytest
from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)
BASE = {"age": 65, "sex": "male", "dzgroup": "ARF/MOSF w/Sepsis", "ca": "no", "num_co": 1, "scoma": 0, "hday": 1,
        "meanbp": 80, "hrt": 100, "resp": 24, "temp": 37.0}
HIGH = {"age": 78, "sex": "female", "dzgroup": "MOSF w/Malig", "ca": "metastatic", "num_co": 3, "scoma": 44, "hday": 5,
        "meanbp": 55, "hrt": 125, "resp": 32, "temp": 38.2}
LOW = {"age": 48, "sex": "male", "dzgroup": "COPD", "ca": "no", "num_co": 0, "scoma": 0, "hday": 1,
       "meanbp": 95, "hrt": 82, "resp": 20, "temp": 36.8}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200
    j = r.json()
    assert j["model"] == "lightgbm" and 0.77 < j["metrics"]["test_roc_auc"] < 0.80
    assert "never be used" in j["disclaimer"]


def test_predict_returns_probability_drivers_and_notice():
    r = client.post("/predict", json=BASE)
    assert r.status_code == 200
    j = r.json()
    assert 0.0 <= j["risk_180d"] <= 1.0
    assert len(j["top_drivers"]) == 8 and j["missing_fields"]
    assert "never be used" in j["disclaimer"]


def test_risk_ordering_matches_clinical_sense():
    low, base, high = (client.post("/predict", json=p).json()["risk_180d"] for p in (LOW, BASE, HIGH))
    assert low < base < high


def test_optional_labs_change_the_estimate_and_reduce_missing_fields():
    a = client.post("/predict", json=BASE).json()
    b = client.post("/predict", json={**BASE, "crea": 4.0, "bun": 80, "alb": 2.0}).json()
    assert len(b["missing_fields"]) == len(a["missing_fields"]) - 3
    assert a["risk_180d"] != b["risk_180d"]


@pytest.mark.parametrize("bad", [
    {"age": 5}, {"sex": "other"}, {"scoma": 150}, {"temp": 60}, {"dzgroup": "Flu"}, {"unknown_field": 1},
])
def test_invalid_input_is_rejected(bad):
    r = client.post("/predict", json={**BASE, **bad})
    assert r.status_code == 422


def test_missing_required_field_is_rejected():
    body = {k: v for k, v in BASE.items() if k != "age"}
    assert client.post("/predict", json=body).status_code == 422
