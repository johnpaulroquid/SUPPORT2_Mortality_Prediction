"""Data dictionary: hand-written meaning/unit/role + ranges and missingness computed from the data."""
import numpy as np
import pandas as pd

from . import config as C

# name: (description, type, unit, role, note)
_SPEC = {
    "age": ("Age at study entry", "numeric", "years", "feature", ""),
    "death": ("Death at any time up to NDI date 31 Dec 1994", "binary", "0/1", "excluded: outcome", "Used only to build the target"),
    "sex": ("Sex", "categorical", "-", "feature", ""),
    "hospdead": ("Death in hospital", "binary", "0/1", "excluded: outcome", ""),
    "slos": ("Days from study entry to discharge", "numeric", "days", "excluded: known only at discharge", ""),
    "d_time": ("Days of follow-up", "numeric", "days", "excluded: outcome", "Used only to build the target"),
    "dzgroup": ("Disease group", "categorical", "-", "feature", "8 groups"),
    "dzclass": ("Disease class", "categorical", "-", "dropped: redundant", "Coarser version of dzgroup"),
    "num_co": ("Number of comorbidities", "count", "count", "feature", ""),
    "edu": ("Years of education", "numeric", "years", "audit only", "Socioeconomic field, not used to predict"),
    "income": ("Household income category", "categorical", "-", "audit only", "Socioeconomic field, not used to predict"),
    "scoma": ("SUPPORT coma score (from Glasgow coma scale), day 3", "numeric", "score 0-100", "feature", "0 = no coma"),
    "charges": ("Hospital charges", "numeric", "US dollars", "excluded: accrues after day 3", ""),
    "totcst": ("Total ratio-of-costs-to-charges (RCC) cost", "numeric", "US dollars", "excluded: accrues after day 3", ""),
    "totmcst": ("Total micro-cost", "numeric", "US dollars", "excluded: accrues after day 3", ""),
    "avtisst": ("Average TISS score over days 3-25", "numeric", "score", "excluded: uses data after day 3", "Treatment intensity"),
    "race": ("Race / ethnicity", "categorical", "-", "audit only", "Used for fairness checks in Step 5"),
    "sps": ("SUPPORT physiology score, day 3", "numeric", "score", "excluded: pre-built prognostic score", ""),
    "aps": ("APACHE III physiology score, day 3", "numeric", "score", "excluded: pre-built prognostic score", ""),
    "surv2m": ("SUPPORT model 2-month survival estimate, day 3", "numeric", "probability", "excluded: benchmark", ""),
    "surv6m": ("SUPPORT model 6-month survival estimate, day 3", "numeric", "probability", "benchmark (comparison only)", "Stored as bench_surv6m"),
    "hday": ("Day in hospital at study entry", "numeric", "days", "feature", ""),
    "diabetes": ("Diabetes as a comorbidity", "binary", "0/1", "feature", ""),
    "dementia": ("Dementia as a comorbidity", "binary", "0/1", "feature", ""),
    "ca": ("Cancer status", "categorical", "-", "feature", "no / yes / metastatic"),
    "prg2m": ("Physician 2-month survival estimate", "numeric", "probability", "excluded: existing clinician prognosis", "Comparison only; 18% missing"),
    "prg6m": ("Physician 6-month survival estimate", "numeric", "probability", "excluded: existing clinician prognosis", "Comparison only; 18% missing"),
    "dnr": ("Do-not-resuscitate order status", "categorical", "-", "excluded: order may follow day 3", "no dnr / dnr before sadm / dnr after sadm"),
    "dnrday": ("Day of DNR order", "numeric", "days", "excluded: order may follow day 3", ""),
    "meanbp": ("Mean arterial blood pressure, day 3", "numeric", "mmHg", "feature", "0 treated as missing"),
    "wblc": ("White blood cell count, day 3", "numeric", "x1000 cells/uL", "feature", "0 treated as missing"),
    "hrt": ("Heart rate, day 3", "numeric", "beats/min", "feature", "0 treated as missing"),
    "resp": ("Respiratory rate, day 3", "numeric", "breaths/min", "feature", "0 treated as missing"),
    "temp": ("Temperature, day 3", "numeric", "degrees C", "feature", ""),
    "pafi": ("PaO2/(0.01 x FiO2), day 3", "numeric", "mmHg", "feature", "Oxygenation ratio"),
    "alb": ("Serum albumin, day 3", "numeric", "g/dL", "feature", ""),
    "bili": ("Bilirubin, day 3", "numeric", "mg/dL", "feature", ""),
    "crea": ("Serum creatinine, day 3", "numeric", "mg/dL", "feature", ""),
    "sod": ("Serum sodium, day 3", "numeric", "mEq/L", "feature", ""),
    "ph": ("Arterial serum pH, day 3", "numeric", "pH units", "feature", ""),
    "glucose": ("Glucose, day 3", "numeric", "mg/dL", "feature", "0 treated as missing"),
    "bun": ("Blood urea nitrogen, day 3", "numeric", "mg/dL", "feature", ""),
    "urine": ("Urine output, day 3", "numeric", "mL/day", "feature", ""),
    "adlp": ("Activities of daily living (ADL), patient report, day 3", "ordinal", "score 0-7", "feature", "Higher = more dependent (from the sfdm2 definition)"),
    "adls": ("ADL, surrogate report, day 3", "ordinal", "score 0-7", "feature", "Higher = more dependent"),
    "sfdm2": ("Functional disability at 2 months", "ordinal", "5 levels", "excluded: measured at 2 months", ""),
    "adlsc": ("ADL imputed and calibrated to the surrogate scale, day 3", "ordinal", "score 0-7", "feature", ""),
}


def build_dictionary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in raw.columns:
        desc, typ, unit, role, note = _SPEC[col]
        s = raw[col]
        if s.dtype == object:
            vc = s.value_counts()
            allowed = "; ".join(f"{k} ({v})" for k, v in vc.items())
        elif s.nunique() <= 2:
            allowed = "0, 1" if set(s.dropna().unique()) <= {0, 1} else str(sorted(s.dropna().unique()))
        else:
            allowed = f"{s.min():.4g} to {s.max():.4g}"
        rows.append({"variable": col, "description": desc, "type": typ, "unit": unit,
                     "observed_values": allowed, "missing_pct": round(100 * s.isna().mean(), 1),
                     "role_in_model": role, "note": note})
    d = pd.DataFrame(rows)
    d.loc[len(d)] = [C.TARGET, "Died within 180 days of study entry (derived: death == 1 and d_time <= 180)",
                     "binary", "0/1", "0, 1", 0.0, "target", "46.8% positive"]
    return d


def to_markdown(d: pd.DataFrame) -> str:
    cols = list(d.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(out)
