import sys; sys.path.insert(0, "scripts")
from nbhelpers import md, code, write, SETUP

cells = []
cells += [md("""
# SUPPORT2 capstone, Steps 1 and 2: problem framing and data

**Programme:** PG Diploma in AI and ML, Pillar 5 capstone  
**Dataset:** SUPPORT2 (UCI / Vanderbilt hbiostat), 9,105 seriously ill hospitalised adults  
**Prediction point:** study day 3 of the hospital stay

This notebook covers **Step 1** (problem statement, task type, technical metrics, business KPIs) and **Step 2** (cited source, feature types, missing values, outliers, distributions and a data dictionary). Steps 3 and 4 are in notebooks 02 and 03.
"""),
code(SETUP),

md("""
## Step 1. Problem framing

### 1.1 Business context
SUPPORT (Study to Understand Prognoses and Preferences for Outcomes and Risks of Treatments) followed adults hospitalised with severe illness at five US medical centres between 1989 and 1994. Clinicians in such patients face two linked decisions in the first days of a stay: how aggressively to treat, and when to start **palliative-care and goals-of-care conversations**. Both depend on a realistic view of how likely the patient is to survive the next months. Doctors' own estimates are known to be imperfect, and palliative-care teams have limited capacity, so a transparent risk estimate can help them decide whom to see first.

### 1.2 Problem statement
> Using only information available by **day 3** of a seriously ill adult's hospital stay, estimate the probability that the patient **dies within 180 days** of study entry, so that care teams can prioritise early palliative-care review and goals-of-care discussions.

| Item | Decision |
|---|---|
| Task type | Supervised **binary classification** that outputs a calibrated probability |
| Unit of prediction | One patient at study day 3 |
| Target | `died_180d` = 1 if `death == 1` and `d_time <= 180`, else 0 |
| Positive class | Died within 180 days |
| Users | Hospital clinicians and palliative-care coordinators (decision support, not an automatic decision) |
| Data rule | Only fields recorded by day 3 may be predictors. Outcomes, later-stay measures and pre-built prognostic scores are excluded (section 2.8) |

### 1.3 Technical metrics
| Metric | Why it is used |
|---|---|
| **ROC-AUC** (primary) | How well the model ranks patients who die within 180 days above those who do not. Threshold-free |
| **PR-AUC** | Precision and recall trade-off for the positive class |
| **Brier score and calibration curve** | The output is read as a probability, so predicted risks must match observed rates |
| **Precision, recall, F1** at stated thresholds | Operating-point behaviour |
| **Precision and recall in the top 20% highest-risk patients** | Matches a review team that can see only a fixed share of patients |

Models are compared on 5-fold cross-validation inside the training set. The test set is used once, at the end.

### 1.4 Business KPIs
These are the outcomes a hospital would track if the model were used. They are **not measured in this project**; they show how the technical metrics connect to value.

| Business KPI | Linked technical metric |
|---|---|
| Share of patients who later die within 180 days that are reviewed early | Recall in the top 20% |
| Share of reviews that go to genuinely high-risk patients (efficient use of specialist time) | Precision in the top 20% |
| Time from admission to a documented goals-of-care conversation | Ranking quality (AUC) |
| Non-beneficial intensive treatment near the end of life | Calibration of high-risk predictions |
| Clinician alert burden (reviews per 100 admissions) | Choice of threshold or review fraction |
| Trust and acceptance by clinicians | Calibration, explainability (Step 5) |

### 1.5 Benchmarks and targets
The dataset contains the original **SUPPORT model's 6-month survival estimate** (`surv6m`) and the **physicians' own 6-month estimate** (`prg6m`). They are not used as predictors but give an honest yardstick; their performance on this exact target is computed in section 2.8.

Working targets (rough, set after a first look at what is achievable, not formally pre-registered): test ROC-AUC within about 0.02 of the SUPPORT model, and a Brier score clearly below the 0.249 of a model that always predicts the average risk.

### 1.6 Assumptions and constraints
* The data are historical (1989 to 1994), from five US teaching hospitals. Practice and patient mix have changed, so results show a method, not a deployable model.
* The model supports clinicians; it must not be the sole basis for treatment limits.
* Race, income and education are **not** used as predictors. They are kept to audit fairness in Step 5.
* Leakage control is part of the problem definition (section 2.8).
"""),

md("""
## Step 2. Data

### 2.1 Source and credit
Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics. The same table is on the UCI Machine Learning Repository (dataset 880, DOI 10.3886/ICPSR02957.v2).

Reference: Knaus WA, Harrell FE, Lynn J, et al. (1995). The SUPPORT prognostic model: Objective estimates of survival for seriously ill hospitalized adults. *Annals of Internal Medicine, 122*, 191-203.
"""),
code("""
raw = data.load_raw()
print("Rows x columns:", raw.shape)
print("Duplicate rows:", raw.duplicated().sum())
raw.head()
"""),

md("""
### 2.2 Feature types
The 47 raw columns contain a mix of numeric measurements, counts, ordinal scores, binary comorbidity flags and categories.
"""),
code("""
dic = dictionary.build_dictionary(raw)
print(dic.groupby(["type", "role_in_model"]).size().unstack(fill_value=0).T.to_string())
print()
print("Predictors used by the models:", len(C.BASE_FEATURES))
print("  categorical:", C.CATEGORICAL)
print("  binary     :", C.BINARY_BASE)
print("  numeric/ordinal:", len(C.CONTINUOUS_BASE))
"""),

md("""
### 2.3 Missing values
Most baseline measurements are recorded on day 3 only when clinically needed, so many fields are missing. Missingness can itself carry information, so the pipeline keeps a missing-value flag for each affected variable (Step 3).
"""),
code("""
miss = raw.isna().mean().mul(100).sort_values(ascending=False)
miss = miss[miss > 0]
fig, ax = plt.subplots(figsize=(7, 6))
colors = ["#c0504d" if c in C.BASE_FEATURES else "#9a9a9a" for c in miss.index]
ax.barh(miss.index[::-1], miss.values[::-1], color=colors[::-1])
ax.set_xlabel("Missing (%)"); ax.set_title("Missing values by column (red = used as predictor)")
save(fig, "02_missing_values"); plt.show()
print(miss.round(1).to_string())
"""),

md("""
### 2.4 Outliers and implausible values
Some physiological readings are impossible for a living patient (for example a heart rate of 0) and a few extreme values look like entry errors (for example albumin of 29 g/dL). The table counts them; Step 3 decides how to treat them.
"""),
code("""
num_cols = C.CONTINUOUS_BASE + ["edu"]
q1, q3 = raw[num_cols].quantile(.25), raw[num_cols].quantile(.75)
iqr = q3 - q1
beyond = ((raw[num_cols] < q1 - 3 * iqr) | (raw[num_cols] > q3 + 3 * iqr)).sum()
zeros = (raw[num_cols] == 0).sum()
out = pd.DataFrame({"min": raw[num_cols].min(), "max": raw[num_cols].max(), "zeros": zeros,
                    "beyond 3xIQR": beyond}).round(2)
out.loc[["meanbp", "hrt", "resp", "wblc", "glucose", "alb", "edu", "bili", "urine", "bun"]]
"""),
code("""
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for ax, c in zip(axes.ravel(), ["meanbp", "hrt", "resp", "wblc", "glucose", "alb", "bili", "bun"]):
    sns.boxplot(x=raw[c], ax=ax, color="#8fb4d9", fliersize=2); ax.set_title(c)
fig.suptitle("Boxplots of selected day-3 measurements"); fig.tight_layout()
save(fig, "02_outlier_boxplots"); plt.show()
"""),

md("""
### 2.5 Distributions
"""),
code("""
cont = ["age", "num_co", "scoma", "hday", "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili",
        "crea", "sod", "ph", "glucose", "bun", "urine", "adlp", "adls", "adlsc"]
fig, axes = plt.subplots(5, 5, figsize=(16, 13))
for ax, c in zip(axes.ravel(), cont):
    sns.histplot(raw[c].dropna(), bins=40, ax=ax, color="#4c72b0"); ax.set_title(c); ax.set_xlabel(""); ax.set_ylabel("")
for ax in axes.ravel()[len(cont):]: ax.axis("off")
fig.suptitle("Distributions of numeric predictors (raw)"); fig.tight_layout()
save(fig, "02_numeric_distributions"); plt.show()
"""),
code("""
fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
for ax, c in zip(axes, ["sex", "dzgroup", "ca", "race", "income"]):
    vc = raw[c].fillna("missing").value_counts()
    ax.barh(vc.index[::-1], vc.values[::-1], color="#55a868"); ax.set_title(c)
fig.tight_layout(); save(fig, "02_categorical_counts"); plt.show()
print(raw[["diabetes", "dementia"]].mean().round(3).to_dict(), "(share with condition)")
"""),

md("""
### 2.6 Target definition and class balance
Survivors are followed for at least 344 days, so nobody is censored before day 180 and the 180-day label is exact for every patient.
"""),
code("""
y = data.make_target(raw)
print("Earliest follow-up among survivors (days):", raw.loc[raw.death == 0, "d_time"].min())
print("Survivors followed for fewer than 180 days (would be censored):", int(((raw.death == 0) & (raw.d_time < 180)).sum()))
print(f"Died within 180 days: {y.sum():,} of {len(y):,} ({y.mean():.1%})")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.histplot(raw.d_time.clip(upper=1000), bins=60, ax=axes[0], color="#4c72b0")
axes[0].axvline(180, color="red", ls="--", label="180 days"); axes[0].legend()
axes[0].set_title("Follow-up time (clipped at 1000 d)")
rate = y.groupby(raw.dzgroup).mean().sort_values()
axes[1].barh(rate.index, rate.values, color="#c0504d"); axes[1].set_title("180-day mortality by disease group")
axes[1].axvline(y.mean(), color="k", ls=":")
age_band = pd.cut(raw.age, [0, 40, 50, 60, 70, 80, 120])
y.groupby(age_band, observed=True).mean().plot.bar(ax=axes[2], color="#8172b2", rot=0)
axes[2].set_title("180-day mortality by age band"); axes[2].set_xlabel("")
fig.tight_layout(); save(fig, "02_target_overview"); plt.show()
"""),

md("""
### 2.7 Data dictionary
The dictionary combines the study documentation with ranges and missingness computed from the data. It is saved to `docs/data_dictionary.csv` and `docs/data_dictionary.md`.
"""),
code("""
dic.to_csv(C.DOCS_DIR / "data_dictionary.csv", index=False)
(C.DOCS_DIR / "data_dictionary.md").write_text("# SUPPORT2 data dictionary\\n\\n" + dictionary.to_markdown(dic) + "\\n")
dic
"""),

md("""
### 2.8 Leakage review: what may not be a predictor
A model for day 3 must not use information that exists only later, or that already contains the answer. The table lists every excluded column and how strongly it separates the target on its own (single-variable ROC-AUC, flipped so that it is at least 0.5; 0.5 means no signal; categorical columns show the death rate by level instead). Some are strongly predictive, which is exactly why they are dangerous; others are weak on their own but still record events after day 3, so they are excluded for timing reasons.
"""),
code("""
from sklearn.metrics import roc_auc_score
rows = []
for col in C.LEAKAGE_COLS:
    s = raw[col]
    if s.dtype == object:
        rate = y.groupby(s.fillna("missing")).mean().round(2).to_dict()
        rows.append({"column": col, "single-variable AUC": np.nan, "note": f"180-day death rate by level: {rate}"})
    else:
        m = s.notna()
        a = roc_auc_score(y[m], s[m]); rows.append({"column": col, "single-variable AUC": round(max(a, 1 - a), 3),
                                                  "note": f"{m.mean():.0%} available"})
leak = pd.DataFrame(rows).merge(dic[["variable", "role_in_model"]], left_on="column", right_on="variable").drop(columns="variable")
leak
"""),
code("""
# Benchmarks on the same target (not used as predictors)
m = raw.surv6m.notna(); a_sup = roc_auc_score(y[m], 1 - raw.surv6m[m])
m2 = raw.prg6m.notna(); a_doc = roc_auc_score(y[m2], 1 - raw.prg6m[m2])
print(f"SUPPORT model 6-month estimate : AUC = {a_sup:.3f}  (n = {m.sum():,})")
print(f"Physician 6-month estimate     : AUC = {a_doc:.3f}  (n = {m2.sum():,}; 18% missing)")
"""),

md("""
### 2.9 Train/test split
The modelling table keeps the 26 candidate predictors, the three audit columns (race, income, education), the SUPPORT benchmark and the target. It is split **once**, stratified on the target, with a fixed seed: 80% for training and cross-validation, 20% held out for the final test.
"""),
code("""
train, test = data.save_processed()
print("train:", train.shape, " test:", test.shape)
print("positive rate  train %.4f | test %.4f" % (train[C.TARGET].mean(), test[C.TARGET].mean()))
print("overlap of patients between train and test:", len(set(train.index) & set(test.index)))
print("columns:", list(train.columns))
"""),

md("""
### Summary of Steps 1 and 2 (decisions carried forward)
Findings are summarised in the cell below so the numbers always match the outputs above.
"""),
code("""
print(f"* {len(raw):,} patients, {raw.shape[1]} raw columns, no duplicate rows.")
print(f"* Target: {y.mean():.1%} died within 180 days; labels are exact (no censoring before day 180).")
print(f"* {len(C.BASE_FEATURES)} predictors; {len(C.LEAKAGE_COLS)} columns excluded as outcomes, later measures or pre-built prognoses; "
      f"{len(C.SENSITIVE_COLS)} fields kept only for the fairness audit.")
worst = miss[[c for c in miss.index if c in C.BASE_FEATURES]].head(5)
print("* Highest missingness among predictors:", ", ".join(f"{k} {v:.0f}%" for k, v in worst.items()))
print(f"* Benchmarks on this target: SUPPORT model AUC {a_sup:.3f}, physicians AUC {a_doc:.3f}.")
"""),
]
write(cells, "notebooks/01_problem_framing_and_data.ipynb")
