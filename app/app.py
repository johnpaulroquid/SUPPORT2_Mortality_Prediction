"""SUPPORT2 180-day mortality risk calculator (Streamlit demo).

Research demonstration only. Trained on 1989-1994 data; not clinically validated;
never use to limit treatment. Run:  streamlit run app/app.py
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src import config as C

st.set_page_config(page_title="SUPPORT2 risk demo", page_icon="🩺", layout="wide")


@st.cache_resource
def load():
    pipe = joblib.load(C.MODELS_DIR / "lightgbm.joblib")
    return pipe, shap.TreeExplainer(pipe[-1])


pipe, explainer = load()

st.title("180-day mortality risk estimate (research demo)")
st.warning(
    "Educational demonstration built on the SUPPORT2 research dataset (1989-1994, five US hospitals). "
    "Not clinically validated. It must never be used to make or limit treatment decisions."
)

DZ = ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Coma", "Colon Cancer", "Lung Cancer", "MOSF w/Malig"]
presets = {
    "Moderate example": dict(age=65, sex="male", dzgroup="ARF/MOSF w/Sepsis", ca="no", num_co=1, scoma=0, hday=1,
                            meanbp=80, hrt=100, resp=24, temp=37.0),
    "Higher-risk example": dict(age=78, sex="female", dzgroup="MOSF w/Malig", ca="metastatic", num_co=3, scoma=44, hday=5,
                                meanbp=55, hrt=125, resp=32, temp=38.2),
    "Lower-risk example": dict(age=48, sex="male", dzgroup="COPD", ca="no", num_co=0, scoma=0, hday=1,
                               meanbp=95, hrt=82, resp=20, temp=36.8),
}
choice = st.sidebar.selectbox("Start from an example", list(presets))
v = presets[choice]

st.sidebar.header("Patient information (by study day 3)")
age = st.sidebar.slider("Age (years)", 18, 100, int(v["age"]))
sex = st.sidebar.selectbox("Sex", ["male", "female"], index=["male", "female"].index(v["sex"]))
dz = st.sidebar.selectbox("Disease group", DZ, index=DZ.index(v["dzgroup"]))
ca = st.sidebar.selectbox("Cancer status", ["no", "yes", "metastatic"], index=["no", "yes", "metastatic"].index(v["ca"]))
num_co = st.sidebar.slider("Number of comorbidities", 0, 9, int(v["num_co"]))
scoma = st.sidebar.slider("Coma score (0 = none, 100 = deepest)", 0, 100, int(v["scoma"]))
hday = st.sidebar.slider("Day in hospital at study entry", 1, 60, int(v["hday"]))
meanbp = st.sidebar.slider("Mean blood pressure (mmHg)", 20, 180, int(v["meanbp"]))
hrt = st.sidebar.slider("Heart rate (beats/min)", 30, 220, int(v["hrt"]))
resp = st.sidebar.slider("Respiratory rate (breaths/min)", 5, 70, int(v["resp"]))
temp = st.sidebar.slider("Temperature (C)", 32.0, 42.0, float(v["temp"]), 0.1)

row = {c: np.nan for c in C.BASE_FEATURES}
row.update(age=age, sex=sex, dzgroup=dz, ca=ca, num_co=num_co, scoma=scoma, hday=hday, meanbp=meanbp, hrt=hrt,
           resp=resp, temp=temp, diabetes=0, dementia=0)

with st.sidebar.expander("Optional lab values and daily-living scores"):
    st.caption("Leave 'recorded' unticked if the test was not done: missing is treated as missing, as in training.")
    opt = {"wblc": ("White cell count (x1000/uL)", 0.0, 100.0, 9.0), "pafi": ("PaO2/FiO2 ratio", 40.0, 800.0, 330.0),
           "alb": ("Albumin (g/dL)", 1.0, 6.0, 3.0), "bili": ("Bilirubin (mg/dL)", 0.1, 40.0, 1.0),
           "crea": ("Creatinine (mg/dL)", 0.2, 15.0, 1.1), "sod": ("Sodium (mEq/L)", 110.0, 175.0, 138.0),
           "ph": ("Arterial pH", 6.8, 7.8, 7.4), "glucose": ("Glucose (mg/dL)", 20.0, 800.0, 130.0),
           "bun": ("BUN (mg/dL)", 1.0, 200.0, 20.0), "urine": ("Urine output (mL/day)", 0.0, 8000.0, 2000.0),
           "adlp": ("Daily-living score, patient report (0-7)", 0.0, 7.0, 0.0), "adls": ("Daily-living score, surrogate (0-7)", 0.0, 7.0, 0.0)}
    for k, (label, lo, hi, d) in opt.items():
        if st.checkbox(f"{label} recorded", key=f"c_{k}"):
            row[k] = st.slider(label, lo, hi, d, key=f"s_{k}")
    row["diabetes"] = int(st.checkbox("Diabetes"))
    row["dementia"] = int(st.checkbox("Dementia"))

X = pd.DataFrame([row])[C.BASE_FEATURES]
p = float(pipe.predict_proba(X)[0, 1])

c1, c2 = st.columns([1, 2])
with c1:
    st.metric("Estimated risk of death within 180 days", f"{p:.0%}")
    st.progress(min(max(p, 0.0), 1.0))
    band = "higher than the typical patient in the study" if p > 0.5 else "lower than or near the study average"
    st.caption(f"The study average was 47%. This estimate is {band}.")
with c2:
    Z = pipe[:-1].transform(X)
    sv = explainer(Z)
    vals = sv.values[0] if sv.values.ndim == 2 else sv.values[0, :, 1]
    s = pd.Series(vals, index=Z.columns)
    top = s.reindex(s.abs().sort_values(ascending=False).index[:8])
    chart_df = pd.DataFrame({"feature": top.index, "effect": top.values,
                             "direction": np.where(top.values > 0, "raises estimate", "lowers estimate")})
    st.subheader("What pushed the estimate up or down")
    st.altair_chart(
        alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("effect:Q", title="effect on risk (log-odds)"),
            y=alt.Y("feature:N", sort=list(top.index), title=None),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises estimate", "lowers estimate"], range=["#E4572E", "#1F8A8A"]), legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["feature", alt.Tooltip("effect:Q", format=".3f")]),
        width="stretch")
    st.caption("Positive bars raise the estimate, negative bars lower it (SHAP values). "
               "'missingindicator_*' means that test was not recorded; this can itself signal severity in this dataset.")

st.divider()
st.markdown(
    "Model: tuned LightGBM, test ROC-AUC 0.785, comparable to the 1995 SUPPORT model (0.790). "
    "Data obtained from hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics. "
    "Reference: Knaus et al. (1995), *Annals of Internal Medicine, 122*, 191-203."
)
