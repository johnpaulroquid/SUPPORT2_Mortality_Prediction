"""FastAPI service for the SUPPORT2 180-day mortality model (research demonstration, advisory only).

Run from the repository root:   uvicorn app.api:app --port 8000
Interactive docs:               http://localhost:8000/docs
"""
import sys
from pathlib import Path
from typing import Literal, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from src import serving  # noqa: E402

app = FastAPI(
    title="SUPPORT2 180-day mortality risk API",
    version="1.0.0",
    description=serving.DISCLAIMER,
)


class Patient(BaseModel):
    """Day-3 information for one patient. Optional fields may be omitted; missing is treated as missing, as in training."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "age": 65, "sex": "male", "dzgroup": "ARF/MOSF w/Sepsis", "ca": "no", "num_co": 1, "scoma": 0, "hday": 1,
        "meanbp": 80, "hrt": 100, "resp": 24, "temp": 37.0}})

    age: float = Field(ge=18, le=110, description="Age in years")
    sex: Literal["male", "female"]
    dzgroup: Literal["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Coma", "Colon Cancer", "Lung Cancer", "MOSF w/Malig"]
    ca: Literal["no", "yes", "metastatic"]
    num_co: int = Field(ge=0, le=9, description="Number of comorbidities")
    scoma: float = Field(ge=0, le=100, description="Coma score (0 none, 100 deepest)")
    hday: int = Field(ge=1, le=100, description="Day in hospital at study entry")
    meanbp: float = Field(ge=20, le=180, description="Mean blood pressure (mmHg)")
    hrt: float = Field(ge=30, le=220, description="Heart rate (beats/min)")
    resp: float = Field(ge=5, le=70, description="Respiratory rate (breaths/min)")
    temp: float = Field(ge=32, le=42, description="Temperature (C)")
    diabetes: Optional[Literal[0, 1]] = 0
    dementia: Optional[Literal[0, 1]] = 0
    wblc: Optional[float] = Field(default=None, ge=0, le=100)
    pafi: Optional[float] = Field(default=None, ge=40, le=800)
    alb: Optional[float] = Field(default=None, ge=1, le=6)
    bili: Optional[float] = Field(default=None, ge=0.1, le=40)
    crea: Optional[float] = Field(default=None, ge=0.2, le=15)
    sod: Optional[float] = Field(default=None, ge=110, le=175)
    ph: Optional[float] = Field(default=None, ge=6.8, le=7.8)
    glucose: Optional[float] = Field(default=None, ge=20, le=800)
    bun: Optional[float] = Field(default=None, ge=1, le=200)
    urine: Optional[float] = Field(default=None, ge=0, le=8000)
    adlp: Optional[float] = Field(default=None, ge=0, le=7, description="Daily-living score, patient report")
    adls: Optional[float] = Field(default=None, ge=0, le=7, description="Daily-living score, surrogate report")
    adlsc: Optional[float] = Field(default=None, ge=0, le=7, description="Calibrated daily-living score")


class Driver(BaseModel):
    feature: str
    effect_log_odds: float
    direction: str


class Prediction(BaseModel):
    risk_180d: float = Field(description="Estimated probability of death within 180 days")
    study_average_risk: float
    band: str
    top_drivers: list[Driver]
    missing_fields: list[str]
    disclaimer: str


@app.get("/health")
def health() -> dict:
    """Liveness check; also confirms the model loads."""
    serving.load_model()
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    """Model, data, metrics and input list."""
    return serving.model_info()


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient) -> dict:
    """Estimate the 180-day death risk and return the main SHAP drivers. Advisory only."""
    return serving.score(patient.model_dump())
