"""Central configuration: paths, seeds, target definition and column groups."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "support2" / "extracted" / "support2.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
DOCS_DIR = ROOT / "docs"

SEED = 42
TEST_SIZE = 0.20
HORIZON_DAYS = 180
TARGET = "died_180d"
BENCHMARK_COL = "bench_surv6m"  # SUPPORT model 6-month survival estimate (comparison only)

# Fields recorded after study day 3, outcomes, or pre-built prognostic scores.
# They are removed from the predictors (see README and notebook 01 for the reasons).
LEAKAGE_COLS = [
    "death", "d_time", "hospdead", "slos", "sfdm2",      # outcomes / follow-up
    "charges", "totcst", "totmcst", "avtisst",           # cost and intensity of care after day 3
    "dnr", "dnrday",                                      # do-not-resuscitate orders can follow day 3
    "prg2m", "prg6m",                                     # physician survival estimates: already a prognosis, kept only as a comparison
    "surv2m", "surv6m",                                   # SUPPORT model predictions (benchmark only)
    "aps", "sps",                                         # pre-built physiology scores
]
REDUNDANT_COLS = ["dzclass"]                              # derived from dzgroup
# Demographic / socioeconomic fields kept out of the model and used to audit fairness in Step 5.
SENSITIVE_COLS = ["race", "income", "edu"]

CATEGORICAL = ["sex", "dzgroup", "ca"]
BINARY_BASE = ["diabetes", "dementia"]
CONTINUOUS_BASE = [
    "age", "num_co", "scoma", "hday", "meanbp", "wblc", "hrt", "resp", "temp",
    "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine",
    "adlp", "adls", "adlsc",
]
BASE_FEATURES = CATEGORICAL + BINARY_BASE + CONTINUOUS_BASE

# Domain-informed fill-in values for missing baseline physiology, from the SUPPORT
# documentation (hbiostat.org, supportdesc.html).
NORMAL_FILL = {"alb": 3.5, "pafi": 333.3, "bili": 1.01, "crea": 1.01,
               "bun": 6.51, "wblc": 9.0, "urine": 2502.0}
