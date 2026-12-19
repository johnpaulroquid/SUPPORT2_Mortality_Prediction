import sys; sys.path.insert(0, "scripts")
from nbhelpers import md, code, write

C = []
def M(t): C.append(md(t))
def K(t): C.append(code(t))

M("""
# SUPPORT2 capstone — predicting 180-day mortality in seriously ill hospitalized adults

One notebook covering **Steps 1 to 5**: problem framing, data, preprocessing and features, tuned models, and critical thinking with explainability and a fairness audit. Run the cells in order (the tuning cell in Step 4 takes about 3 minutes).

Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics.
""")

# ------------------------------------------------------------------ STEP 1
M("""
## Step 1 — Problem framing

### Problem statement
Using only information available by **day 3** of a seriously ill adult's hospital stay, estimate the probability that the patient **dies within 180 days** of study entry, so that care teams can prioritise early palliative-care review and goals-of-care discussions.

| Item | Decision |
|---|---|
| Task type | Supervised **binary classification** that outputs a calibrated probability |
| Target | `died_180d` = 1 if `death == 1` and `d_time <= 180`, else 0 |
| Positive class | Died within 180 days |
| Users | Clinicians and palliative-care coordinators (decision support, not an automatic decision) |
| Data rule | Only fields recorded by day 3 may be predictors; outcomes, later-stay measures and pre-built prognoses are excluded |

### Technical metrics
- **ROC-AUC** (primary): how well the model ranks patients who die above those who survive.
- **PR-AUC**: precision and recall trade-off for the positive class.
- **Brier score and calibration curve**: the output is read as a probability, so predicted risks must match observed rates.
- **Precision, recall, F1** at stated thresholds.
- **Precision and recall in the top 20% highest-risk patients**: matches a review team that can see only a fixed share of patients.

### Business KPIs (to track in a pilot; not measured in this notebook)
| Business KPI | Linked technical metric |
|---|---|
| Share of patients who later die that are reviewed early | Recall in the top 20% |
| Share of reviews that go to genuinely high-risk patients | Precision in the top 20% |
| Time from admission to a documented goals-of-care conversation | Ranking quality (AUC) |
| Non-beneficial intensive treatment near the end of life | Calibration of high-risk predictions |
| Clinician alert burden (reviews per 100 admissions) | Choice of threshold or review fraction |
| Clinician trust and acceptance | Calibration, explainability (Step 5) |

### Benchmark and assumptions
- The dataset includes the original **SUPPORT model's 6-month survival estimate** (`surv6m`). It is not a predictor but is used as a yardstick.
- The data are historical (1989 to 1994) from five US teaching hospitals, so results demonstrate a method and are not a deployable model.
- Race, income and education are **not** used as predictors; they are kept to audit fairness in Step 5.
""")

# ------------------------------------------------------------------ STEP 2
M("""
## Step 2 — Data collection and understanding

The SUPPORT2 file (`data/raw/support2/extracted/support2.csv`) has 9,105 rows and 47 columns (the first column in the file is an unnamed row number). Reference: Knaus WA, Harrell FE, Lynn J, et al. (1995). The SUPPORT prognostic model: Objective estimates of survival for seriously ill hospitalized adults. *Annals of Internal Medicine, 122*, 191-203.

### Data dictionary (grouped; the full table with units and ranges is in `docs/data_dictionary.csv`)

| Variable(s) | Type | Meaning / allowed values | Role |
|---|---|---|---|
| age, sex, dzgroup, ca, num_co, diabetes, dementia | numeric / categorical / binary | Demographics, disease group (8 groups), cancer status (no / yes / metastatic), comorbidity count and flags | Predictors |
| scoma, hday | numeric | Coma score 0 to 100; day in hospital at study entry | Predictors |
| meanbp, hrt, resp, temp | numeric | Blood pressure (mmHg), heart rate, respiratory rate, temperature (C), day 3 | Predictors |
| wblc, pafi, alb, bili, crea, sod, ph, glucose, bun, urine | numeric | Day-3 laboratory values (units in the full dictionary) | Predictors |
| adlp, adls, adlsc | ordinal 0 to 7 | Activities of daily living, patient, surrogate and calibrated | Predictors |
| death, d_time, hospdead, slos, sfdm2 | outcomes / follow-up | Death, follow-up days, in-hospital death, length of stay, disability at 2 months | Excluded |
| charges, totcst, totmcst, avtisst, dnr, dnrday | later-stay information | Costs, treatment intensity and DNR orders that continue after day 3 | Excluded |
| aps, sps, surv2m, surv6m, prg2m, prg6m | pre-built prognoses | Physiology scores, SUPPORT model and physician survival estimates | Excluded (surv6m kept for comparison only) |
| race, income, edu | demographic / socioeconomic | Self-reported race, income category, years of education | Audit only |

The notebook checks actual missing values, duplicates, data types, ranges and class balance rather than assuming them.
""")

K("""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, brier_score_loss

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 110})

SEED = 42
DATA_PATH = "../data/raw/support2/extracted/support2.csv"   # change if you run the notebook from another folder
""")

K("""
# Read the raw file (the first column is an unnamed row number) and tidy column names
df = pd.read_csv(DATA_PATH, index_col=0)
df.columns = [c.replace(".", "_") for c in df.columns]
df.index.name = "row"

df.head()
""")

K("""
print("Dataset Shape:", df.shape)

print("\\nColumn Names:")
print(list(df.columns))

print("\\nMissing cells in total:", int(df.isnull().sum().sum()))
print("Duplicate Rows:", df.duplicated().sum())

print("\\nData types:")
print(df.dtypes.value_counts())
""")

M("""
### Initial data-quality interpretation

The dataset has 9,105 patients, 47 columns and no duplicate rows. Missing values are common, because many laboratory tests are only done when a doctor thinks they are needed. Missing values are examined in detail below, because a missing test can itself carry information. Always rerun the checks if the file is replaced.
""")

K("""
# Build the target: died within 180 days of study entry
df["died_180d"] = ((df["death"] == 1) & (df["d_time"] <= 180)).astype(int)

print(df["died_180d"].value_counts())
print(df["died_180d"].value_counts(normalize=True).round(3) * 100)

# Check that nobody is censored before day 180 (survivors followed for fewer than 180 days)
print("\\nSurvivors followed for fewer than 180 days:", int(((df.death == 0) & (df.d_time < 180)).sum()))
print("Earliest follow-up among survivors (days):", df.loc[df.death == 0, "d_time"].min())

sns.countplot(x="died_180d", data=df)
plt.title("Died within 180 days")
plt.xlabel("Target (0 = alive at 180 days, 1 = died)")
plt.show()
""")

M("""
Interpretation: 4,265 of 9,105 patients (46.8%) died within 180 days, so the two classes are fairly balanced and class imbalance is not a major concern here (checked again in Step 5). Every survivor was followed for at least 344 days, so the 180-day label is exact for every patient.
""")

K("""
# Missing values in the columns that will be used as predictors
categorical = ["sex", "dzgroup", "ca"]
binary_base = ["diabetes", "dementia"]
continuous_base = ["age", "num_co", "scoma", "hday", "meanbp", "wblc", "hrt", "resp", "temp",
                   "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine",
                   "adlp", "adls", "adlsc"]
base_features = categorical + binary_base + continuous_base

miss = df[base_features].isna().mean().mul(100).sort_values(ascending=False)
miss = miss[miss > 0]

plt.figure(figsize=(7, 4))
plt.barh(miss.index[::-1], miss.values[::-1], color="#c0504d")
plt.xlabel("Missing (%)")
plt.title("Missing values in the predictors")
plt.show()

# Is a missing value informative?  Example: patient-reported daily-living score (adlp)
a = df.loc[df.adlp.isna(), "died_180d"].mean()
b = df.loc[df.adlp.notna(), "died_180d"].mean()
print(f"Death rate when adlp is missing: {a:.1%}   when adlp is recorded: {b:.1%}")
""")

M("""
Interpretation: the patient-reported daily-living score (`adlp`) is missing for 62% of patients, followed by urine output, glucose and BUN (about half each). Missingness is not random: mortality is 56% when `adlp` is missing and 31% when it is recorded, so missing-value flags will be kept in Step 3.
""")

K("""
# Leakage review: columns that are outcomes, only known after day 3, or already a prognosis
leakage_cols = ["death", "d_time", "hospdead", "slos", "sfdm2",
                "charges", "totcst", "totmcst", "avtisst",
                "dnr", "dnrday", "prg2m", "prg6m", "surv2m", "surv6m", "aps", "sps"]
redundant_cols = ["dzclass"]                  # a coarser copy of dzgroup
sensitive_cols = ["race", "income", "edu"]    # kept out of the model, used for the fairness audit

# How strongly does each excluded numeric column separate the target on its own?  (0.5 = no signal)
rows = []
for col in leakage_cols:
    s = df[col]
    if s.dtype == object:
        continue
    m = s.notna()
    auc = roc_auc_score(df.loc[m, "died_180d"], s[m])
    rows.append({"column": col, "single-variable AUC": round(max(auc, 1 - auc), 3), "available (%)": round(100 * m.mean())})
pd.DataFrame(rows).set_index("column").T
""")

M("""
Interpretation: some excluded columns are strongly predictive on their own (for example `d_time` and `death`, which *are* the outcome) and others are weak but still record events after day 3 (costs, treatment intensity, DNR orders, length of stay). A model that used them would look better but could not be used on day 3. The two existing survival estimates (`surv6m` from the SUPPORT model, `prg6m` from physicians) are not predictors but are used for comparison:
""")

K("""
# Benchmarks on the same target (not used as predictors)
m1 = df.surv6m.notna(); m2 = df.prg6m.notna()
print(f"SUPPORT model 6-month estimate : AUC = {roc_auc_score(df.died_180d[m1], 1 - df.surv6m[m1]):.3f}  (n = {m1.sum():,})")
print(f"Physician 6-month estimate     : AUC = {roc_auc_score(df.died_180d[m2], 1 - df.prg6m[m2]):.3f}  (n = {m2.sum():,}; 18% missing)")
""")

K("""
# Modelling table: predictors + audit columns + benchmark + target
frame = df.drop(columns=leakage_cols + redundant_cols).copy()
frame["bench_surv6m"] = df["surv6m"]          # SUPPORT model estimate, for comparison only

# One stratified 80/20 split, fixed seed. The test set is used once, at the very end.
train, test = train_test_split(frame, test_size=0.20, stratify=frame["died_180d"], random_state=SEED)

X_train, y_train = train[base_features], train["died_180d"]
X_test, y_test = test[base_features], test["died_180d"]

print("Training Data:", X_train.shape, "| Testing Data:", X_test.shape)
print("Death rate train %.3f | test %.3f" % (y_train.mean(), y_test.mean()))
print("Patients in both sets:", len(set(train.index) & set(test.index)))
""")

# ------------------------------------------------------------------ STEP 3
M("""
# Step 3 — Preprocessing, applied EDA and feature engineering

Rules followed: everything that learns from data (clipping limits, medians, scaling, one-hot levels) is fitted **inside the scikit-learn pipeline** on training data only, and every experiment below uses the training set only.
""")

K("""
# Nulls, duplicates and impossible values (training set)
print("Duplicate rows in training set:", X_train.duplicated().sum())

# A value of exactly 0 is not physiological for these measurements, so it will be treated as missing
zero_as_missing = ["meanbp", "hrt", "resp", "wblc", "glucose"]
print("\\nZeros that cannot be real measurements:")
print((X_train[zero_as_missing] == 0).sum())

# Outliers: values beyond 3 x IQR from the quartiles
q1, q3 = X_train[continuous_base].quantile(.25), X_train[continuous_base].quantile(.75)
iqr = q3 - q1
beyond = ((X_train[continuous_base] < q1 - 3 * iqr) | (X_train[continuous_base] > q3 + 3 * iqr)).sum()
print("\\nValues beyond 3 x IQR (top 6 columns):")
print(beyond.sort_values(ascending=False).head(6))
""")

K("""
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for ax, c in zip(axes.ravel(), ["meanbp", "hrt", "resp", "wblc", "glucose", "alb", "bili", "bun"]):
    sns.boxplot(x=X_train[c], ax=ax, color="#8fb4d9", fliersize=2)
    ax.set_title(c)
fig.suptitle("Boxplots of selected day-3 measurements (raw)")
fig.tight_layout()
plt.show()
""")

M("""
Interpretation: some readings are impossible for a living patient (zero heart rate, zero blood pressure) and are recording codes for "not measured"; they will be treated as missing. Laboratory values such as bilirubin, white cell count, creatinine and BUN have long right tails, so they will be **log-transformed** and then **clipped (winsorized)** at the 0.5th and 99.5th percentiles learned on the training data. Extreme values are not deleted, because every patient is kept.
""")

K("""
# Univariate view: how well does each variable separate survivors from non-survivors?  (0.5 = no signal)
tmp = X_train.copy()
for c in zero_as_missing:
    tmp.loc[tmp[c] == 0, c] = np.nan

uni = {}
for c in continuous_base + binary_base:
    v = tmp[c]; m = v.notna()
    if m.sum() > 100 and v[m].nunique() > 1:
        uni[c] = roc_auc_score(y_train[m], v[m])
uni = pd.Series(uni)
top = (uni - 0.5).abs().sort_values(ascending=False).head(12)

plt.figure(figsize=(6.5, 4.5))
plt.barh(top.index[::-1], uni[top.index][::-1], color="#4c72b0")
plt.axvline(0.5, color="k", ls=":")
plt.xlabel("single-variable AUC (0.5 = no information)")
plt.title("Strongest single predictors (training set)")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, c in zip(axes, ["dzgroup", "ca", "sex"]):
    r = y_train.groupby(X_train[c]).mean().sort_values()
    ax.barh(r.index, r.values, color="#8172b2"); ax.axvline(y_train.mean(), color="k", ls=":")
    ax.set_title(f"180-day mortality by {c}")
fig.tight_layout(); plt.show()
""")

K("""
# Correlations between numeric predictors (Spearman)
corr = tmp[continuous_base].corr(method="spearman")

plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, square=True)
plt.title("Spearman correlation of numeric predictors (training set)")
plt.show()

pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().rename("rho")
pairs.loc[pairs.abs().sort_values(ascending=False).index].head(5).round(2)
""")

M("""
Interpretation: no single variable is strong (the best single-variable AUCs are around 0.6: coma score, daily-living scores, hospital day at entry and age), so predictive skill comes from combining many weak signals. Disease group and cancer status separate risk clearly: patients with multi-organ failure with malignancy or in coma have about 75% mortality, compared with 27% for heart failure. The strongest correlations are `adls` with `adlsc` (almost the same variable), creatinine with BUN (0.78), and `adlp` with `adlsc` (0.58). Highly correlated columns are not dropped, because tree models are unaffected and regularization stabilizes the linear model.
""")

M("""
### Preprocessing and feature engineering pipeline
1. `ClinicalCleaner`: zeros to missing, domain features (shock index, BUN/creatinine ratio, eight clinical threshold flags and their count), and a log transform of skewed labs.
2. `Winsorizer`: clip each numeric column to the 0.5th and 99.5th percentiles of the training data.
3. Median imputation plus a **missing-value flag** for every column that has missing values.
4. Standardization of numeric columns and one-hot encoding of sex, disease group and cancer status.
""")

K("""
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LOG_COLS = ["wblc", "bili", "crea", "bun", "glucose", "urine", "hday"]          # right-skewed
ENGINEERED = ["shock_index", "bun_crea_ratio", "n_abnormal"]
FLAGS = ["hypotension", "tachycardia", "tachypnea", "low_pafi", "acidosis",
         "hyponatremia", "hypoalbuminemia", "hyperbilirubinemia"]
# SUPPORT-documentation "normal" values, used only in the imputation comparison below
NORMAL_FILL = {"alb": 3.5, "pafi": 333.3, "bili": 1.01, "crea": 1.01, "bun": 6.51, "wblc": 9.0, "urine": 2502.0}


class ClinicalCleaner(BaseEstimator, TransformerMixin):
    # Stateless cleaning and domain features
    def __init__(self, normal_fill=False):
        self.normal_fill = normal_fill
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        for c in zero_as_missing:
            X.loc[X[c] == 0, c] = np.nan
        if self.normal_fill:
            for c, v in NORMAL_FILL.items():
                X[f"{c}_was_missing"] = X[c].isna().astype(int)
                X[c] = X[c].fillna(v)
        X["shock_index"] = X["hrt"] / X["meanbp"]
        X["bun_crea_ratio"] = X["bun"] / X["crea"]
        X["hypotension"] = (X["meanbp"] < 60).astype(int)
        X["tachycardia"] = (X["hrt"] > 120).astype(int)
        X["tachypnea"] = (X["resp"] > 30).astype(int)
        X["low_pafi"] = (X["pafi"] < 200).astype(int)
        X["acidosis"] = (X["ph"] < 7.30).astype(int)
        X["hyponatremia"] = (X["sod"] < 130).astype(int)
        X["hypoalbuminemia"] = (X["alb"] < 2.5).astype(int)
        X["hyperbilirubinemia"] = (X["bili"] > 2.0).astype(int)
        X["n_abnormal"] = X[FLAGS].sum(axis=1)
        for c in LOG_COLS:
            X[c] = np.log1p(X[c])
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    # Clip each column to quantiles learned on the training data
    def __init__(self, lower=0.005, upper=0.995):
        self.lower = lower
        self.upper = upper
    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)
    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_ if input_features is None else input_features, dtype=object)


class DropCols(BaseEstimator, TransformerMixin):
    # Drop named columns (used for ablation experiments)
    def __init__(self, cols=()):
        self.cols = cols
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X.drop(columns=[c for c in self.cols if c in X.columns])


def build_preprocessor(normal_fill=False):
    num_cols = continuous_base + ENGINEERED
    bin_cols = binary_base + FLAGS + ([f"{c}_was_missing" for c in NORMAL_FILL] if normal_fill else [])
    num = Pipeline([("winsor", Winsorizer()),
                    ("impute", SimpleImputer(strategy="median", add_indicator=not normal_fill)),
                    ("scale", StandardScaler())])
    prep = ColumnTransformer([("num", num, num_cols),
                              ("bin", "passthrough", bin_cols),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)],
                             verbose_feature_names_out=False)
    prep.set_output(transform="pandas")      # keep column names for SHAP and LightGBM
    return Pipeline([("clean", ClinicalCleaner(normal_fill=normal_fill)), ("prep", prep)])


pre = build_preprocessor().fit(X_train, y_train)
Z_train = pre.transform(X_train)
names = list(Z_train.columns)
print("Before:", X_train.shape, "| After:", Z_train.shape, "| blanks left:", int(Z_train.isna().sum().sum()))
print("Missing-value flags:", len([n for n in names if n.startswith("missingindicator_")]),
      "| engineered columns:", len([n for n in names if n in ENGINEERED + FLAGS]))
""")

M("""
### Do the preprocessing choices help? (ablation)
Ablation means removing one ingredient and checking whether the result gets worse. Scores are 5-fold cross-validated ROC-AUC on the training set; the "+/-" is the fold-to-fold standard deviation, so differences smaller than it are noise.
""")

K("""
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

def cv_auc(pipe):
    s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=5)
    return s.mean(), s.std()

def simple_lr():  return LogisticRegression(max_iter=3000, C=0.5, random_state=SEED)
def simple_gbm(): return LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=40, subsample=0.8,
                                        subsample_freq=1, colsample_bytree=0.7, n_jobs=1, random_state=SEED, verbose=-1)

eng_cols = [n for n in names if n in ENGINEERED + FLAGS]
ind_cols = [n for n in names if n.startswith("missingindicator_")]

def variant(clf, drop=(), normal_fill=False):
    steps = [("pre", build_preprocessor(normal_fill))]
    if drop:
        steps.append(("drop", DropCols(list(drop))))
    return Pipeline(steps + [("clf", clf)])

rows = {}
for label, kw in {"Full recipe (median fill + missing flags + domain features)": {},
                  "Without domain features": {"drop": eng_cols},
                  "Without missing flags": {"drop": ind_cols},
                  "SUPPORT normal-value fill instead of median": {"normal_fill": True}}.items():
    r = {}
    for mname, mk in [("logistic regression", simple_lr), ("LightGBM", simple_gbm)]:
        m, s = cv_auc(variant(mk(), **kw)); r[mname] = f"{m:.3f} (+/- {s:.3f})"
    rows[label] = r
pd.DataFrame(rows).T
""")

M("""
Interpretation: removing the **missing-value flags** is the one change that clearly hurts (about 0.008 to 0.009 AUC for both models), so they are kept. The **domain features** change AUC by 0.002 or less, but they are readable by clinicians, so they are kept for interpretability. The SUPPORT normal-value fill-in scores slightly lower than median fill with flags, so median fill is the default.
""")

K("""
# Feature selection: does keeping only the top-k features help? (selection done inside each CV fold)
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from functools import partial

def kbest(k, clf):
    sel = SelectKBest(partial(mutual_info_classif, random_state=SEED), k=k).set_output(transform="pandas")
    return Pipeline([("pre", build_preprocessor()), ("sel", sel), ("clf", clf)])

res = {}
for k in [10, 20, 30, 45, "all"]:
    res[str(k)] = {"logistic regression": cv_auc(kbest(k, simple_lr()))[0], "LightGBM": cv_auc(kbest(k, simple_gbm()))[0]}
res = pd.DataFrame(res).T
res.plot(marker="o", figsize=(6, 3.8))
plt.xlabel("number of features kept"); plt.ylabel("CV ROC-AUC"); plt.title("Does feature selection help?")
plt.show()
res.round(3)
""")

K("""
# PCA: squash the standardized numeric block into a few components
from sklearn.decomposition import PCA

num_names = [n for n in Z_train.columns if n in continuous_base + ENGINEERED]
pca = PCA(random_state=SEED).fit(Z_train[num_names])
cum = np.cumsum(pca.explained_variance_ratio_)
n80, n90 = int(np.searchsorted(cum, .8) + 1), int(np.searchsorted(cum, .9) + 1)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(range(1, 16), pca.explained_variance_ratio_[:15], color="#4c72b0"); axes[0].plot(range(1, 16), cum[:15], "o-", color="#c0504d")
axes[0].set_xlabel("component"); axes[0].set_title("Scree plot (bars) and cumulative variance (line)")
sc = pca.transform(Z_train[num_names])[:, :2]
idx = np.random.default_rng(SEED).choice(len(sc), 2500, replace=False)
axes[1].scatter(sc[idx, 0], sc[idx, 1], c=y_train.values[idx], cmap="coolwarm", s=8, alpha=.6)
axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2"); axes[1].set_title("First two components (red = died within 180 d)")
plt.show()

print(f"PC1 explains {pca.explained_variance_ratio_[0]:.1%} and PC2 {pca.explained_variance_ratio_[1]:.1%}; {n80} components give 80% and {n90} give 90% of the variance (of {len(num_names)})")

pca_pipe = Pipeline([("pre", build_preprocessor()), ("pca", PCA(n_components=20, random_state=SEED)), ("clf", simple_lr())])
print("Logistic regression on 20 PCA components: CV AUC %.3f | on the original features: %.3f" % (cv_auc(pca_pipe)[0], cv_auc(variant(simple_lr()))[0]))
""")

M("""
Interpretation: **feature selection does not help**: CV AUC keeps rising as more features are kept and is highest with all of them (30 features lose about 0.01, 10 features lose about 0.04), so all 66 columns are kept and regularization controls noise. **PCA** is used to understand the data only: the first component explains only about 13.5% of the variance and 15 components are needed for 80%, so the predictors carry mostly independent information. Compressing them also hurts accuracy (logistic regression on 20 components 0.687 versus 0.765) and makes the model harder for clinicians to read.

**Final preprocessing decisions:** zeros to missing; log transform and winsorizing; median imputation with missing flags; standardization and one-hot encoding; domain features kept; no hard feature selection and no PCA in the final models.
""")

# ------------------------------------------------------------------ STEP 4
M("""
# Step 4 — Model building, tuning and evaluation

Six models are compared, each inside the same preprocessing pipeline and tuned with `RandomizedSearchCV` (30 random configurations, 5-fold stratified cross-validation, ROC-AUC as the selection metric) on the **training set only**. The held-out test set is scored once.

| Model | Plain description |
|---|---|
| Baseline (prior) | Always predicts the average risk; the "if you cannot beat this, stop" model |
| Logistic regression | A weighted checklist; simple and transparent |
| Random forest | Many decision trees voting |
| XGBoost and LightGBM | Trees built one after another, each correcting the previous ones |
| Neural network (MLP) | Layers of small calculators |
""")

K("""
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
import json, time, os

def pipe(clf):
    return Pipeline([("pre", build_preprocessor()), ("clf", clf)])

zoo = {
    "baseline_prior": (pipe(DummyClassifier(strategy="prior")), {}),
    "logistic_regression": (pipe(LogisticRegression(max_iter=3000, random_state=SEED)),
        {"clf__C": loguniform(1e-3, 1e2), "clf__class_weight": [None, "balanced"]}),
    "random_forest": (pipe(RandomForestClassifier(n_jobs=1, random_state=SEED)),
        {"clf__n_estimators": randint(200, 600), "clf__max_depth": [None, 6, 8, 12, 16],
         "clf__min_samples_leaf": randint(2, 30), "clf__max_features": ["sqrt", "log2", 0.3, 0.5]}),
    "xgboost": (pipe(XGBClassifier(tree_method="hist", n_jobs=1, random_state=SEED, eval_metric="logloss")),
        {"clf__n_estimators": randint(150, 700), "clf__learning_rate": loguniform(0.01, 0.2), "clf__max_depth": randint(2, 7),
         "clf__min_child_weight": randint(1, 20), "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
         "clf__reg_lambda": loguniform(0.1, 30)}),
    "lightgbm": (pipe(LGBMClassifier(n_jobs=1, random_state=SEED, verbose=-1)),
        {"clf__n_estimators": randint(150, 700), "clf__learning_rate": loguniform(0.01, 0.2), "clf__num_leaves": randint(4, 48),
         "clf__min_child_samples": randint(10, 80), "clf__subsample": uniform(0.6, 0.4), "clf__subsample_freq": [1],
         "clf__colsample_bytree": uniform(0.5, 0.5), "clf__reg_lambda": loguniform(0.1, 30)}),
    "mlp": (pipe(MLPClassifier(max_iter=600, early_stopping=True, random_state=SEED)),
        {"clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)], "clf__alpha": loguniform(1e-5, 1e-1),
         "clf__learning_rate_init": loguniform(5e-4, 1e-2)}),
}
print("Models to tune:", list(zoo))
""")

K("""
# Evaluation helpers
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, f1_score

def top_fraction_stats(y, p, frac=0.2):
    # precision and recall among the `frac` of patients with the highest predicted risk
    y = np.asarray(y); k = int(round(len(y) * frac))
    idx = np.argsort(-np.asarray(p), kind="stable")[:k]
    return {"precision": y[idx].mean(), "recall": y[idx].sum() / y.sum()}

def evaluate_model(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    t = top_fraction_stats(y, p, 0.2)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "precision_top20": t["precision"], "recall_top20": t["recall"]}

def bootstrap_ci(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed); y, p = np.asarray(y), np.asarray(p); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], p[i]))
    return tuple(np.quantile(v, [0.025, 0.975]))

def paired_bootstrap_diff(y, p_a, p_b, n=1000, seed=SEED):
    # 95% interval for AUC(a) - AUC(b) on the same patients
    rng = np.random.default_rng(seed); y, p_a, p_b = map(np.asarray, (y, p_a, p_b)); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    return float(np.mean(d)), tuple(np.quantile(d, [0.025, 0.975]))

def expected_calibration_error(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any())
""")

K("""
# Tune every model with cross-validation on the training set, then score the held-out test set (about 3 minutes)
from sklearn.model_selection import cross_validate

scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "neg_brier": "neg_brier_score"}
best_models, test_pred, rows, best_params = {}, {}, [], {}

for name, (pipeline, space) in zoo.items():
    t0 = time.time()
    if space:
        search = RandomizedSearchCV(pipeline, space, n_iter=30, scoring=scoring, refit="roc_auc", cv=cv,
                                    n_jobs=-1, random_state=SEED, error_score="raise").fit(X_train, y_train)
        best, i, r = search.best_estimator_, search.best_index_, search.cv_results_
        cv_row = {"cv_roc_auc": r["mean_test_roc_auc"][i], "cv_roc_auc_sd": r["std_test_roc_auc"][i],
                  "cv_pr_auc": r["mean_test_pr_auc"][i], "cv_brier": -r["mean_test_neg_brier"][i]}
        best_params[name] = search.best_params_
    else:
        best = pipeline.fit(X_train, y_train)
        r = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        cv_row = {"cv_roc_auc": r["test_roc_auc"].mean(), "cv_roc_auc_sd": r["test_roc_auc"].std(),
                  "cv_pr_auc": r["test_pr_auc"].mean(), "cv_brier": -r["test_neg_brier"].mean()}
        best_params[name] = {}
    p = best.predict_proba(X_test)[:, 1]
    lo, hi = bootstrap_ci(y_test, p)
    rows.append({"model": name, **cv_row, **{f"test_{k}": v for k, v in evaluate_model(y_test, p).items()},
                 "test_roc_auc_lo": lo, "test_roc_auc_hi": hi})
    best_models[name], test_pred[name] = best, p
    print(f"{name:20s} CV AUC {cv_row['cv_roc_auc']:.4f}  test AUC {rows[-1]['test_roc_auc']:.4f}  ({time.time()-t0:.0f}s)")

results = pd.DataFrame(rows).set_index("model")
pred = pd.DataFrame(test_pred, index=X_test.index)
""")

K("""
# The production models used by the demo app are saved by `python -m src.train` (same code, importable classes).
# Here we only check that this notebook reproduces those saved results exactly.
saved_path = "../models/metrics.csv"
if os.path.exists(saved_path):
    saved = pd.read_csv(saved_path).set_index("model")
    diff = (saved.loc[results.index, ["cv_roc_auc", "test_roc_auc", "test_brier"]] - results[["cv_roc_auc", "test_roc_auc", "test_brier"]]).abs().max().max()
    print("Largest difference from the saved results of src/train.py:", diff)
else:
    print("No saved results found; run `python -m src.train` to create them.")

order = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp", "baseline_prior"]
tbl = results.loc[order, ["cv_roc_auc", "cv_roc_auc_sd", "test_roc_auc", "test_roc_auc_lo", "test_roc_auc_hi", "test_pr_auc", "test_brier"]].round(3)
tbl.columns = ["CV AUC", "CV sd", "TEST AUC", "test 95% low", "test 95% high", "PR-AUC", "Brier"]
tbl
""")

K("""
results.loc[order, ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_precision_top20", "test_recall_top20"]].round(3)
""")

M("""
Interpretation: the three tree-based models (LightGBM, XGBoost, random forest) are the best, with test AUC 0.782 to 0.785 and CV AUC 0.770 to 0.774; logistic regression (0.768) and the neural network (0.767) are about 0.015 lower; the baseline sits at exactly 0.5. CV and test results agree closely, so the models are not overfitted to the training data. All models improve strongly on the baseline Brier score of 0.249 (the best is 0.188). The 95% interval around each test AUC is about plus or minus 0.02 because the test set has 1,821 patients, so tiny differences are not meaningful.
""")

K("""
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
colors = dict(zip(order, ["#4c72b0", "#55a868", "#dd8452", "#c0504d", "#8172b2", "#999999"]))
for k in order[:-1]:
    f, t, _ = roc_curve(y_test, pred[k]); axes[0].plot(f, t, color=colors[k], label=f"{k} ({results.loc[k, 'test_roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(y_test, pred[k]); axes[1].plot(rc, pr, color=colors[k], label=k)
    obs, mp = __import__("sklearn.calibration", fromlist=["calibration_curve"]).calibration_curve(y_test, pred[k], n_bins=10, strategy="quantile")
    axes[2].plot(mp, obs, "o-", color=colors[k], ms=4, label=k)

# SUPPORT model benchmark
sup = 1 - test["bench_surv6m"]; mk = sup.notna()
f, t, _ = roc_curve(y_test[mk], sup[mk]); axes[0].plot(f, t, "k--", label=f"SUPPORT model ({roc_auc_score(y_test[mk], sup[mk]):.3f})")
axes[0].plot([0, 1], [0, 1], ":", color="grey"); axes[0].set_title("ROC curves (test set)"); axes[0].legend(fontsize=8)
axes[1].axhline(y_test.mean(), ls=":", color="grey"); axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision"); axes[1].set_title("Precision-recall curves"); axes[1].legend(fontsize=8)
axes[2].plot([0, 1], [0, 1], ":", color="grey"); axes[2].set_xlabel("mean predicted probability"); axes[2].set_ylabel("observed death rate")
axes[2].set_title("Calibration (10 quantile bins)"); axes[2].legend(fontsize=8)
fig.tight_layout(); plt.show()

pd.DataFrame({k: {"Brier": brier_score_loss(y_test, pred[k]), "ECE (10 bins)": expected_calibration_error(y_test, pred[k])} for k in order}).T.round(4)
""")

M("""
Interpretation: the ROC and precision-recall curves of the three tree models almost overlap and sit above logistic regression and the neural network. Calibration is close to the diagonal for all models (expected calibration error 0.02 to 0.06, random forest worst), so a predicted "70%" really does mean about 70 in 100 similar patients.

### Comparison with the SUPPORT benchmark
The original SUPPORT model also used a physiology score that is deliberately excluded here. A **paired bootstrap** on the same test patients shows whether an AUC gap is larger than chance (an interval that contains 0 means the gap could be luck).
""")

K("""
mk = test["bench_surv6m"].notna().values
yb, pb = y_test.values[mk], (1 - test["bench_surv6m"].values[mk])
rows = []
for k in ["random_forest", "xgboost", "lightgbm", "mlp"]:
    d, (lo, hi) = paired_bootstrap_diff(yb, pred[k].values[mk], pb)
    rows.append({"model": k, "model AUC": roc_auc_score(yb, pred[k].values[mk]), "SUPPORT AUC": roc_auc_score(yb, pb),
                 "difference": d, "95% low": lo, "95% high": hi, "interval excludes 0": (lo > 0) or (hi < 0)})
print(f"Patients with a benchmark value in the test set: {mk.sum()}")
display(pd.DataFrame(rows).set_index("model").round(4))

# Do the models differ from each other?
rows = []
for a_, b_ in [("lightgbm", "logistic_regression"), ("xgboost", "logistic_regression"), ("random_forest", "logistic_regression"),
               ("mlp", "logistic_regression"), ("lightgbm", "xgboost"), ("lightgbm", "random_forest")]:
    d, (lo, hi) = paired_bootstrap_diff(y_test.values, pred[a_].values, pred[b_].values)
    rows.append({"A": a_, "B": b_, "AUC(A) - AUC(B)": d, "95% low": lo, "95% high": hi, "interval excludes 0": (lo > 0) or (hi < 0)})
pd.DataFrame(rows).set_index(["A", "B"]).round(4)
""")

M("""
Interpretation: on the 1,821 test patients (all have a benchmark value), the SUPPORT model scores AUC 0.790. LightGBM, XGBoost and random forest are 0.004 to 0.007 lower and the intervals include 0, so the models **match but do not beat** the 1995 benchmark; the neural network is 0.022 lower and clearly different. Among our own models, the tree-based ones beat logistic regression by 0.015 to 0.018 AUC (intervals exclude 0) and are statistically indistinguishable from each other. **LightGBM** is chosen as the primary model because it has the best cross-validated AUC and Brier score; XGBoost would serve equally well.
""")

K("""
# Operating points for the best model (chosen by cross-validated AUC, not by looking at the test set)
best_name = results.loc[order[:-1], "cv_roc_auc"].idxmax()
p = pred[best_name].values
print("Best model by cross-validated AUC:", best_name)

rows = []
for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    pr_ = (p >= thr).astype(int)
    rows.append({"threshold": thr, "flagged (%)": 100 * pr_.mean(), "precision": precision_score(y_test, pr_), "recall": recall_score(y_test, pr_), "f1": f1_score(y_test, pr_)})
display(pd.DataFrame(rows).set_index("threshold").round(3))

print("Base rate of death within 180 days: %.3f" % y_test.mean())
rows = [{"review top": f"{int(f * 100)}%", **top_fraction_stats(y_test, p, f)} for f in [0.1, 0.2, 0.3, 0.5]]
pd.DataFrame(rows).set_index("review top").round(3)
""")

M("""
Interpretation: reviewing the **top 10%** of patients by predicted risk gives 91% precision but reaches only 19% of deaths; the **top 20%** gives 85% precision and 37% recall (base rate 47%); the **top 30%** gives 80% and 51%. A threshold of 0.4 gives the best F1 (0.72) but flags 58% of patients, which is too many for a limited team; a threshold of 0.7 flags 21% with 86% precision. The right operating point depends on review capacity and on the harm of missing a patient versus an unnecessary review, which is a clinical decision.
""")

# ------------------------------------------------------------------ STEP 5
M("""
# Step 5 — Critical thinking, ethical AI and bias auditing

### 5.1 Model risks and limitations
- **Class imbalance:** the classes are 47% / 53%; checked below.
- **Data leakage:** columns known only after day 3, or already a prognosis, were excluded; demonstrated below. Preprocessing is fitted on training folds only.
- **Overfitting:** compare training, cross-validation and test performance.
- **False negatives:** a patient who dies but is ranked low receives no early review. **False positives:** a patient flagged high-risk who survives may receive an unnecessary review or distress.
- **Historical data:** 1989 to 1994, five US teaching hospitals. Practice, patients and documentation have changed.
- **Data-collection artifacts:** one top driver is a missing-value flag (see 5.2).
- **Coarse sensitive attributes:** self-reported race and income categories; small groups cannot be assessed.
""")

K("""
# Class imbalance: does re-weighting the classes change anything?
print(f"Positive rate: {y_train.mean():.1%} train, {y_test.mean():.1%} test")
params = {k.replace("clf__", ""): v for k, v in best_params["lightgbm"].items()}
def tuned_lgb(**kw):
    return Pipeline([("pre", build_preprocessor()), ("clf", LGBMClassifier(**{**params, **kw}, n_jobs=1, random_state=SEED, verbose=-1))])
plain = cross_val_score(tuned_lgb(), X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=5).mean()
balanced = cross_val_score(tuned_lgb(class_weight="balanced"), X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=5).mean()
print(f"CV AUC: plain {plain:.4f} | class_weight='balanced' {balanced:.4f}")
""")

M("""
Interpretation: re-weighting the classes changes CV AUC by about 0.0001, so no resampling (for example SMOTE) is needed. We avoid it because it can distort predicted probabilities.
""")

K("""
# Leakage: what happens if the excluded columns are added back?  (a big jump is the signature of leakage)
Z_cv = build_preprocessor().fit(X_train, y_train).transform(X_train)
base_auc = plain
out = {"clean model (what we use)": base_auc}
for label, cols in {"+ aps, sps (pre-built prognostic scores)": ["aps", "sps"], "+ surv6m (SUPPORT model estimate)": ["surv6m"],
                    "+ avtisst, dnrday (later-stay information)": ["avtisst", "dnrday"], "+ slos (length of stay)": ["slos"]}.items():
    extra = df.loc[X_train.index, cols]
    Zx = pd.concat([Z_cv, extra.fillna(extra.median())], axis=1)
    out[label] = cross_val_score(LGBMClassifier(**params, n_jobs=1, random_state=SEED, verbose=-1), Zx, y_train, cv=cv, scoring="roc_auc", n_jobs=5).mean()
pd.Series(out, name="CV AUC").round(4).to_frame()
""")

M("""
Interpretation: adding the excluded columns raises CV AUC from 0.774 to between 0.796 and 0.840: later-stay treatment intensity and DNR timing give the biggest jump (0.840), then pre-built physiology scores (0.801), the SUPPORT estimate (0.799) and length of stay (0.796). The gains look attractive but cannot be used on day 3, because the information does not yet exist or already encodes clinicians' judgement.
""")

K("""
# Overfitting: training score versus held-out scores
from sklearn.model_selection import learning_curve

rows = []
for name in order[:-1]:
    rows.append({"model": name, "train AUC": roc_auc_score(y_train, best_models[name].predict_proba(X_train)[:, 1]),
                 "CV AUC": results.loc[name, "cv_roc_auc"], "test AUC": results.loc[name, "test_roc_auc"]})
ov = pd.DataFrame(rows).set_index("model"); ov["train - test"] = ov["train AUC"] - ov["test AUC"]
display(ov.round(3))

sizes, trs, vas = learning_curve(tuned_lgb(), X_train, y_train, cv=cv, scoring="roc_auc", train_sizes=np.linspace(.15, 1, 6), n_jobs=5, random_state=SEED)
plt.figure(figsize=(6, 4))
plt.plot(sizes, trs.mean(1), "o-", label="training"); plt.plot(sizes, vas.mean(1), "o-", label="validation")
plt.xlabel("training patients"); plt.ylabel("AUC"); plt.legend(); plt.title("Learning curve, tuned LightGBM")
plt.show()
""")

M("""
Interpretation: random forest fits the training data almost perfectly (train AUC 0.935 versus test 0.782), which is typical of forests and the reason models are judged on held-out data. LightGBM and XGBoost show a moderate gap (about 0.07); logistic regression and the neural network barely overfit (under 0.02). Crucially, the **held-out** scores (CV and test) agree for every model, and the learning curve shows validation AUC flattening as data grow, so more data of the same kind would help only slightly. Controls used: tuned regularization, a test set used once, and bootstrap intervals.

### 5.2 Explainability: SHAP, LIME, partial dependence and ICE
SHAP gives each feature a signed contribution to each patient's predicted risk (log-odds). The model explained is the tuned LightGBM.
""")

K("""
import shap

pipe_best = best_models["lightgbm"]
Z_test = pipe_best[:-1].transform(X_test)
explainer = shap.TreeExplainer(pipe_best[-1])
sv = explainer(Z_test)
vals = sv.values if sv.values.ndim == 2 else sv.values[..., 1]

imp = pd.Series(np.abs(vals).mean(0), index=Z_test.columns).sort_values(ascending=False)
print("Top 10 features by mean |SHAP|:"); print(imp.head(10).round(3).to_string())

shap.summary_plot(vals, Z_test, show=False, max_display=15)
plt.title("SHAP summary (test set): colour = feature value")
plt.show()
""")

M("""
Interpretation: the biggest drivers are the **coma score**, whether the patient-reported daily-living score (`adlp`) was **missing**, **age**, **cancer status**, the calibrated daily-living score, hospital day at entry, creatinine and number of comorbidities. Directions are medically sensible: deeper coma, older age, metastatic cancer and kidney trouble push risk up. **Caution:** the second-largest driver is a missing-data flag. `adlp` is patient-reported, so it is probably blank when the patient was too ill to answer. This is real information in this dataset but reflects how data were collected in 1989 to 1994, and it must be re-checked before any real use.
""")

K("""
# Local explanations: why did the model give THIS patient this risk?
p_test = pred["lightgbm"].values
order_i = np.argsort(p_test)
cases = {"highest predicted risk": order_i[-1], "lowest predicted risk": order_i[0],
         "a surprising miss (died, predicted low risk)": int(np.where(y_test.values == 1)[0][np.argmin(p_test[y_test.values == 1])])}
for title, i in cases.items():
    print(f"{title}: predicted risk {p_test[i]:.2f}, actual outcome {'died' if y_test.values[i] else 'survived'} within 180 days")
    shap.plots.waterfall(sv[i] if sv.values.ndim == 2 else sv[i, :, 1], max_display=10, show=False)
    plt.title(title); plt.show()
""")

K("""
# LIME gives a second opinion by fitting a small simple model around one patient
from lime.lime_tabular import LimeTabularExplainer

Z_tr_best = pipe_best[:-1].transform(X_train)
lime_ex = LimeTabularExplainer(Z_tr_best.values, feature_names=list(Z_tr_best.columns), class_names=["alive", "died"],
                               mode="classification", random_state=SEED)
rows = []
for title, i in cases.items():
    e = lime_ex.explain_instance(Z_test.values[i], pipe_best[-1].predict_proba, num_features=8, num_samples=3000)
    shap_top = list(pd.Series(vals[i], index=Z_test.columns).abs().sort_values(ascending=False).index[:5])
    rows.append({"patient": title, "SHAP top 5": ", ".join(shap_top), "LIME top 5 (rules)": " | ".join(f for f, _ in e.as_list()[:5])})
pd.set_option("display.max_colwidth", 140)
pd.DataFrame(rows).set_index("patient")
""")

M("""
Interpretation: for all three patients SHAP and LIME name overlapping drivers (coma score, the missing-ADL flag and cancer status; age is prominent in the SHAP lists and disease group in the LIME rules). LIME presents threshold rules and SHAP signed contributions, so the wording differs but the story is consistent. SHAP is exact for tree models and is used as the main explanation; LIME is random and approximate and serves as a cross-check. The third patient (died, but predicted risk only about 9%) shows that the model is a risk estimate, not a verdict.
""")

K("""
# Partial dependence (average effect, red) and ICE (one line per patient, grey)
from sklearn.inspection import PartialDependenceDisplay

sample = X_test.sample(300, random_state=SEED)
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
PartialDependenceDisplay.from_estimator(pipe_best, sample, ["scoma", "age", "hday", "alb"], kind="both", ax=axes, subsample=60,
                                        random_state=SEED, ice_lines_kw={"color": "#9ab", "alpha": .35, "linewidth": .8},
                                        pd_line_kw={"color": "#c0504d", "linewidth": 2.5})
for ax in axes:
    ax.set_ylabel("predicted risk")
fig.tight_layout(); plt.show()
""")

M("""
Interpretation: predicted risk rises steadily with coma score and with age (a visible step near 60 to 62 years), and rises with hospital day at entry before levelling off (the flat part beyond about 40 days comes from clipping extreme values). Albumin has a small step near 4 g/dL (lower albumin gives slightly higher risk). The grey ICE lines are nearly parallel, so each feature has a similar effect for different patients; the main differences between patients are their baseline risk. Partial dependence describes the model, not cause and effect.

### 5.3 Fairness audit — what can and cannot be concluded
Race, income and education were **not** predictors, but leaving them out does not guarantee fair behaviour (other variables can act as proxies and base rates differ), so outcomes are measured by group. Test-set subgroups are small (only 16 Asian and 21 "other" patients), so we use **out-of-fold predictions for all 9,105 patients**: each patient is scored by a model that never saw them, with the tuned settings.

Measures per group: AUC (equal ranking quality), calibration gap (average predicted risk minus actual death rate), and, when the top 20% highest-risk patients are flagged, the flag rate, true-positive rate (TPR, share of deaths flagged) and false-positive rate (FPR). A TPR gap is the "equal opportunity" gap.
""")

K("""
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

full = pd.concat([train, test])
Xf, yf = full[base_features], full["died_180d"]
oof = cross_val_predict(clone(pipe_best), Xf, yf, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        method="predict_proba", n_jobs=5)[:, 1]
print("Out-of-fold AUC on all patients: %.4f (n = %d)" % (roc_auc_score(yf, oof), len(yf)))

aud = full[["sex", "race", "income", "age", "edu"]].copy()
aud["y"], aud["p"] = yf.values, oof
aud["age_band"] = pd.cut(aud.age, [0, 50, 65, 75, 120], labels=["<=50", "51-65", "66-75", ">75"])
aud["race_grp"] = aud.race.replace({"hispanic": "other groups", "asian": "other groups", "other": "other groups"}).fillna("missing")
aud["income_grp"] = aud.income.fillna("missing")
aud["flag"] = aud.p >= np.quantile(aud.p, 0.80)          # one global rule for everyone: flag the top 20%

def group_table(col, min_n=100):
    rows = []
    for g, s in aud.groupby(col, observed=True):
        if len(s) < min_n or s.y.nunique() < 2:
            continue
        rng = np.random.default_rng(0)
        b = [roc_auc_score(s.y.values[i], s.p.values[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(300))]
        rows.append({"group": g, "n": len(s), "death rate": s.y.mean(), "mean predicted": s.p.mean(), "calibration gap": s.p.mean() - s.y.mean(),
                     "AUC": roc_auc_score(s.y, s.p), "AUC low": np.quantile(b, .025), "AUC high": np.quantile(b, .975),
                     "flag rate": s.flag.mean(), "TPR": s.flag[s.y == 1].mean(), "FPR": s.flag[s.y == 0].mean()})
    return pd.DataFrame(rows).set_index("group")

tabs = {c: group_table(c) for c in ["sex", "race_grp", "income_grp", "age_band"]}
for c, t in tabs.items():
    print(f"\\n=== {c} ==="); print(t.round(3).to_string())
""")

K("""
allt = pd.concat(tabs); lab = [f"{a}: {b}" for a, b in allt.index]; yy = np.arange(len(allt))[::-1]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
axes[0].errorbar(allt["AUC"], yy, xerr=[allt["AUC"] - allt["AUC low"], allt["AUC high"] - allt["AUC"]], fmt="o", color="#4c72b0"); axes[0].set_title("AUC by group (95% interval)")
axes[1].barh(yy, allt["calibration gap"], color="#8172b2"); axes[1].axvline(0, color="k"); axes[1].set_title("Calibration gap (predicted minus actual)")
axes[2].barh(yy - .2, allt["TPR"], .4, label="TPR", color="#c0504d"); axes[2].barh(yy + .2, allt["FPR"], .4, label="FPR", color="#999"); axes[2].legend(); axes[2].set_title("Top-20% flag rule: TPR and FPR")
for ax in axes:
    ax.set_yticks(yy); ax.set_yticklabels(lab if ax is axes[0] else [])
fig.tight_layout(); plt.show()

pd.DataFrame({c: {"max AUC gap": t.AUC.max() - t.AUC.min(), "max TPR gap": t.TPR.max() - t.TPR.min(), "max FPR gap": t.FPR.max() - t.FPR.min(),
                  "max |calibration gap|": t["calibration gap"].abs().max()} for c, t in tabs.items()}).T.round(3)
""")

M("""
Interpretation:
- **Sex:** essentially equal (AUC 0.780 vs 0.775, calibration gap under 0.01, TPR 0.36 vs 0.34).
- **Race (Black, white, other groups pooled):** calibration is excellent for every group (gap under 0.01). AUC is *higher* for Black patients (0.809, n = 1,391) than for white patients (0.770), and TPR differs by only 0.04. Asian, Hispanic and "other" patients had to be pooled because each group is too small, so conclusions for them are weak.
- **Income:** calibration is good except for the highest-income group (above $50k, n = 684), where risk is **over-predicted** by 4 percentage points (46% predicted, 42% actual). TPR ranges from 0.32 to 0.40, with the highest in the "missing income" group, which also has the highest death rate.
- **Age:** AUC is similar across bands (0.76 to 0.79) and calibration is good, but TPR rises from 0.30 (50 or younger) to 0.40 (over 75), because older patients truly have a higher death rate (39% versus 53%) and so more of them land in the top 20%.

The model's probabilities are well calibrated for all groups, which is the property that matters most for a risk estimate. The remaining TPR differences mostly follow differences in real risk, not a model that is less accurate for a group, but they still deserve attention.
""")

K("""
# Could the model use race, income or education indirectly?  (proxy check; AUC 0.5 = cannot predict it)
Zf = build_preprocessor().fit(Xf, yf).transform(Xf)
rows = []
for label, target, known in [("Black vs others (race)", (aud.race == "black").astype(int), aud.race.notna()),
                             ("income below $11k (known only)", (aud.income == "under $11k").astype(int), aud.income.notna())]:
    s = cross_val_score(LogisticRegression(max_iter=2000, C=.3), Zf[known.values], target[known], cv=cv, scoring="roc_auc", n_jobs=5)
    rows.append({"sensitive attribute": label, "AUC of predicting it from model features": s.mean()})
display(pd.DataFrame(rows).set_index("sensitive attribute").round(3))

# Does adding the sensitive columns change accuracy?  (if not, leaving them out costs nothing)
Zs = pd.concat([Zf, pd.get_dummies(full[["race", "income"]].fillna("missing")).astype(float), full[["edu"]].fillna(full.edu.median())], axis=1)
a1 = cross_val_score(LGBMClassifier(**params, n_jobs=1, random_state=SEED, verbose=-1), Zf, yf, cv=cv, scoring="roc_auc", n_jobs=5).mean()
a2 = cross_val_score(LGBMClassifier(**params, n_jobs=1, random_state=SEED, verbose=-1), Zs, yf, cv=cv, scoring="roc_auc", n_jobs=5).mean()
print(f"CV AUC without race/income/education: {a1:.4f}  |  with them: {a2:.4f}  (difference {a2 - a1:+.4f})")
""")

M("""
Interpretation: the allowed features can predict race (Black versus others) with AUC 0.66 and low income with AUC 0.67: modest but real, so proxy information exists (for example through disease mix and hospital-stay patterns). Even so, adding race, income and education directly changes CV AUC by only -0.0002, so excluding them costs nothing in accuracy. Fairness therefore rests on the group results above, not on the assumption that leaving out a column makes the model fair.

### Mitigation experiment: group-specific cut-offs
The simplest post-processing fix keeps the model unchanged and chooses a **separate cut-off for each group** so that every group has the same TPR (equal opportunity). It is tested on the grouping with the largest TPR gap (age band). Cut-offs are chosen on one half of the patients and evaluated on the other half.
""")

K("""
col = "age_band"
rng = np.random.default_rng(SEED); half = rng.random(len(aud)) < .5
A_, B_ = aud[half], aud[~half]
groups = list(tabs[col].index)

target_tpr = A_[A_.y == 1].flag.mean()                              # overall TPR on the fitting half
thr = {g: np.quantile(A_[(A_[col] == g) & (A_.y == 1)].p, 1 - target_tpr) for g in groups}

def report(df_, rule):
    out = {}
    for g in groups:
        s = df_[df_[col] == g]; f = rule(s, g)
        out[g] = {"n": len(s), "TPR": f[s.y == 1].mean(), "FPR": f[s.y == 0].mean(), "flag rate": f.mean()}
    return pd.DataFrame(out).T

single = report(B_, lambda s, g: s.p >= np.quantile(A_.p, .8))
grp = report(B_, lambda s, g: s.p >= thr[g])
print("Held-out half. One cut-off for everyone:"); print(single.round(3).to_string())
print("\\nGroup-specific cut-offs (equal opportunity):"); print(grp.round(3).to_string())
print("\\nTPR gap before %.3f -> after %.3f | FPR gap before %.3f -> after %.3f" %
      (single.TPR.max() - single.TPR.min(), grp.TPR.max() - grp.TPR.min(), single.FPR.max() - single.FPR.min(), grp.FPR.max() - grp.FPR.min()))
print("Cut-offs:", {g: round(float(v), 3) for g, v in thr.items()}, "| single cut-off: %.3f" % np.quantile(A_.p, .8))
""")

M("""
Interpretation: group-specific cut-offs shrink the TPR gap across age bands (about 0.115 to 0.073 on the held-out half) with little effect on the FPR gap and an unchanged overall flag rate (about 21%). **Most of the improvement comes from raising the bar for the oldest group**: their cut-off rises from about 0.695 to about 0.734 and their TPR falls from about 0.41 to 0.35, while the youngest group's cut-off barely moves (about 0.692 versus 0.695) and its TPR stays near 0.30; in other words, the "fix" mainly reviews fewer patients over 75 who are genuinely at high risk. The estimates are also noisy (about 400 deaths per group in each half).

**Recommendation:** do not apply this mitigation automatically. Because calibration is already good in every age band, one cut-off that reflects true risk is clinically defensible, and equalizing TPR would trade away review of high-risk older patients. A better design is one risk scale, regular group reporting, and capacity-based thresholds chosen by clinicians.

### 5.4 Human oversight and summary of limits
- Treat the model as **decision support**. High-risk alerts should follow a documented review and escalation process, and the model must never be the basis for limiting treatment.
- Maintain correction routes, access controls, audit logs and monitoring of calibration and flag rates by group.
- **Explainability:** drivers are medically plausible; SHAP, LIME and PDP/ICE agree; one driver (missing ADL score) reflects data collection and needs scrutiny.
- **Fairness:** well calibrated for sex, race groups and age bands; one mild over-prediction for the highest-income group; flag rates differ by age mostly because real risk differs; small groups (Asian, Hispanic, other) cannot be assessed reliably.
- **Limits:** 1989 to 1994 data from five US hospitals; the model matches but does not beat a 1995 benchmark; results demonstrate a method, not clinical readiness. Real use would need revalidation on recent local data, clinician oversight, prospective testing and ongoing monitoring.
""")

if __name__ == "__main__":
    write(C, "notebooks/SUPPORT2_Capstone_Steps1-5_Complete.ipynb")
