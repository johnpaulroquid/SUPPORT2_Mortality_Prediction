import sys; sys.path.insert(0, "scripts")
from nbhelpers import md, code, write, SETUP
import json, pathlib

DEC = json.loads(pathlib.Path("scripts/nb02_decisions.json").read_text()) if pathlib.Path("scripts/nb02_decisions.json").exists() else {}
def d(key, default="*(decision text added after the experiment has run)*"):
    return md(DEC.get(key, default))

cells = [md("""
# SUPPORT2 capstone, Step 3: preprocessing, EDA and feature engineering

This notebook covers **Step 3**: nulls, duplicates and outliers; scaling and encoding; domain features; exploratory visuals and correlations; feature selection and PCA.

Rules followed throughout:
* Every experiment uses the **training set only** (5-fold cross-validation). The test set is not touched until Step 4.
* Anything learned from data (clipping limits, medians, scaling, one-hot levels) is fitted **inside** the scikit-learn pipeline, so it is learned from the training part of each fold and cannot leak.
"""),
code(SETUP + '''
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier

train, test = data.load_processed()
X_tr, y_tr = data.xy(train)
print("training rows:", len(X_tr), "| predictors:", X_tr.shape[1], "| positive rate: %.3f" % y_tr.mean())
cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)

def cv_auc(pipe, X=None, y=None):
    X = X_tr if X is None else X; y = y_tr if y is None else y
    s = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=5)
    return s.mean(), s.std()

def lr(): return LogisticRegression(max_iter=3000, C=0.5, random_state=C.SEED)
def gbm(): return LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=40,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=1,
                                 random_state=C.SEED, verbose=-1)
'''),

md("""
## 3.1 Nulls, duplicates and implausible values
"""),
code("""
print("Duplicate rows in the training set:", X_tr.duplicated().sum())
zero_cols = features.ZERO_AS_MISSING
z = pd.DataFrame({"zeros in training data": (X_tr[zero_cols] == 0).sum(),
                  "share of rows (%)": ((X_tr[zero_cols] == 0).mean() * 100).round(2),
                  "missing before (%)": (X_tr[zero_cols].isna().mean() * 100).round(2)})
print("A value of exactly 0 is not physiological for these measurements, so it is treated as missing:")
z
"""),
code("""
cleaned = features.ClinicalCleaner().transform(X_tr)
before = X_tr[C.CONTINUOUS_BASE].isna().mean() * 100
after = cleaned[C.CONTINUOUS_BASE].isna().mean() * 100
miss_tbl = pd.DataFrame({"missing before (%)": before.round(1), "missing after cleaning (%)": after.round(1)})
miss_tbl = miss_tbl[miss_tbl.max(axis=1) > 0].sort_values("missing after cleaning (%)", ascending=False)
miss_tbl
"""),
md("""
**Handling of nulls.** Missing numeric values are replaced by the training-set **median**, and a 0/1 **missing flag** is added for every variable that has missing values in training. The flag lets a model use the fact that a test was or was not done (for example a patient too well to need a blood gas). The alternative, the *normal-value fill-in* recommended in the SUPPORT documentation, is compared in section 3.4.
"""),

md("""
## 3.2 Outliers: winsorising
Extreme values are not deleted. They are **clipped** to the 0.5th and 99.5th percentiles learned on the training data, which limits their pull on linear models and neural networks while keeping every patient. Highly skewed lab values (white cell count, bilirubin, creatinine, BUN, glucose, urine output, hospital day at entry) are also log-transformed first.
"""),
code("""
wins = features.Winsorizer().fit(cleaned[C.CONTINUOUS_BASE])
lim = pd.DataFrame({"lower limit": wins.lo_, "upper limit": wins.hi_}, index=C.CONTINUOUS_BASE)
vals = cleaned[C.CONTINUOUS_BASE]
lim["rows clipped (%)"] = (((vals < lim["lower limit"]) | (vals > lim["upper limit"])).mean() * 100).round(2)
lim.round(2)
"""),
code("""
logged = ["wblc", "bili", "crea", "bun", "glucose", "urine"]
fig, axes = plt.subplots(2, 6, figsize=(17, 5.5))
for j, c in enumerate(logged):
    sns.histplot(X_tr[c].dropna(), bins=40, ax=axes[0, j], color="#c0504d"); axes[0, j].set_title(f"{c} (raw)")
    sns.histplot(cleaned[c].dropna(), bins=40, ax=axes[1, j], color="#4c72b0"); axes[1, j].set_title(f"{c} (log1p)")
    for r in (0, 1): axes[r, j].set_xlabel(""); axes[r, j].set_ylabel("")
fig.suptitle("Effect of the log transform on skewed lab values"); fig.tight_layout()
save(fig, "03_log_transform"); plt.show()
"""),

md("""
## 3.3 Scaling and encoding
* **Numeric and ordinal predictors:** clip, impute (median), then standardise to mean 0 and standard deviation 1. Tree models do not need this, but logistic regression and the neural network do, and it does no harm elsewhere.
* **Binary flags** (diabetes, dementia and the clinical threshold flags): kept as 0/1.
* **Categorical predictors** (sex, disease group, cancer status): **one-hot encoded**. Levels unseen in training are ignored at prediction time.
"""),
code("""
pre = features.build_preprocessor().fit(X_tr, y_tr)
Z_tr = pre.transform(X_tr)
names = list(Z_tr.columns)
print("Processed training matrix:", Z_tr.shape, "| NaNs left:", int(Z_tr.isna().sum().sum()))
groups = {"standardised numeric": [n for n in names if n in features.continuous_columns()],
          "missing flags": features.indicator_output_columns(names),
          "binary flags": [n for n in names if n in features.binary_columns()],
          "one-hot categories": [n for n in names if n.split("_")[0] in C.CATEGORICAL and n not in features.continuous_columns()]}
for k, v in groups.items(): print(f"{k:22s}: {len(v):2d}  {v[:6]}{' ...' if len(v) > 6 else ''}")
Z_tr[features.continuous_columns()].describe().loc[["mean", "std", "min", "max"]].round(2).T.head(8)
"""),

md("""
## 3.4 Domain-informed features
Features a clinician would recognise, created from day-3 measurements only:

| Feature | Meaning |
|---|---|
| `shock_index` | heart rate divided by mean blood pressure; rises in circulatory shock |
| `bun_crea_ratio` | urea to creatinine ratio; dehydration and kidney problems |
| `hypotension`, `tachycardia`, `tachypnea` | mean BP below 60, heart rate above 120, breathing rate above 30 |
| `low_pafi`, `acidosis`, `hyponatremia` | oxygenation ratio below 200, pH below 7.30, sodium below 130 |
| `hypoalbuminemia`, `hyperbilirubinemia` | albumin below 2.5 g/dL, bilirubin above 2 mg/dL |
| `n_abnormal` | how many of the eight threshold flags are present (overall physiological derangement) |

Each design choice is tested with **ablation**: the same model is cross-validated with and without the feature group, so a choice is kept only if it helps or at least does not hurt.
"""),
code("""
eng_cols = features.engineered_output_columns(names)
ind_cols = features.indicator_output_columns(names)

def variant(clf, drop=(), normal_fill=False):
    steps = [("pre", features.build_preprocessor(normal_fill))]
    if drop: steps.append(("drop", features.DropCols(list(drop))))
    return Pipeline(steps + [("clf", clf)])

rows = []
for label, kw in {
    "A. median fill + missing flags + engineered features (current)": {},
    "B. without engineered features": {"drop": eng_cols},
    "C. without missing flags": {"drop": ind_cols},
    "D. SUPPORT normal-value fill + was-missing flags": {"normal_fill": True},
}.items():
    r = {"variant": label}
    for mname, mk in [("logistic regression", lr), ("LightGBM", gbm)]:
        m, s = cv_auc(variant(mk(), **kw)); r[f"{mname} CV AUC"] = round(m, 4); r[f"{mname} sd"] = round(s, 4)
    rows.append(r)
abl = pd.DataFrame(rows).set_index("variant"); abl
"""),
d("dec_ablation"),

md("""
## 3.5 Exploratory data analysis
### Which variables separate survivors from non-survivors?
Each predictor is scored on its own by ROC-AUC against the target (0.5 means no signal). Missing values are ignored for this plot.
"""),
code("""
uni = {}
for c in features.continuous_columns() + features.binary_columns():
    v = cleaned[c]; m = v.notna() & (v.nunique() > 1)
    if m.sum() > 100:
        a = roc_auc_score(y_tr[m], v[m]); uni[c] = a
uni = pd.Series(uni)
order = (uni - 0.5).abs().sort_values(ascending=False).index[:20]
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(order[::-1], (uni[order] - 0.5)[::-1], color=["#c0504d" if uni[c] > .5 else "#4c72b0" for c in order[::-1]])
ax.set_xlabel("single-variable AUC minus 0.5 (red: higher value = higher risk)"); ax.set_title("Strongest single predictors (training set)")
save(fig, "03_univariate_auc"); plt.show()
uni_tbl = uni.round(3).loc[order]; uni_tbl.to_frame("single-variable AUC").T
"""),
code("""
top = [c for c in order if c in C.CONTINUOUS_BASE][:8]
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
plot_df = cleaned[top].copy(); plot_df["outcome"] = y_tr.map({0: "alive at 180 d", 1: "died <=180 d"})
for ax, c in zip(axes.ravel(), top):
    sns.boxplot(data=plot_df, x="outcome", y=c, ax=ax, palette=["#55a868", "#c0504d"], fliersize=1.5, hue="outcome", legend=False)
    ax.set_xlabel(""); ax.set_title(c)
fig.suptitle("Top continuous predictors by outcome (after cleaning)"); fig.tight_layout()
save(fig, "03_top_predictors_by_outcome"); plt.show()
"""),
md("### Categorical predictors and informative missingness"),
code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, c in zip(axes, ["dzgroup", "ca", "sex"]):
    r = y_tr.groupby(X_tr[c]).agg(["mean", "size"]).sort_values("mean")
    ax.barh(r.index, r["mean"], color="#8172b2"); ax.axvline(y_tr.mean(), color="k", ls=":"); ax.set_title(f"180-day mortality by {c}")
    for i, (m, n) in enumerate(zip(r["mean"], r["size"])): ax.text(m + .005, i, f"n={n}", va="center", fontsize=8)
fig.tight_layout(); save(fig, "03_categorical_vs_target"); plt.show()

mv = [c for c in C.CONTINUOUS_BASE if X_tr[c].isna().mean() > 0.2]
tab = pd.DataFrame({c: {"mortality if missing": y_tr[X_tr[c].isna()].mean(), "mortality if recorded": y_tr[X_tr[c].notna()].mean()} for c in mv}).T.round(3)
tab["difference"] = (tab["mortality if missing"] - tab["mortality if recorded"]).round(3)
print("Is a missing value informative? (variables with more than 20% missing)")
tab
"""),
md("### Correlations between predictors"),
code("""
corr_cols = [c for c in C.CONTINUOUS_BASE + ["shock_index", "bun_crea_ratio", "n_abnormal"]]
corr = cleaned[corr_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={"label": "Spearman correlation"}, square=True,
            xticklabels=True, yticklabels=True)
ax.set_title("Spearman correlation of numeric predictors (training set)")
save(fig, "03_correlation_heatmap"); plt.show()
pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().rename("rho")
pairs.loc[pairs.abs().sort_values(ascending=False).index].head(8).round(2).to_frame()
"""),
d("dec_eda"),

md("""
## 3.6 Feature selection
Three different views of importance are computed on the preprocessed training data, then combined:
1. **Filter**: mutual information between each feature and the target.
2. **Embedded, linear**: absolute coefficients of an L1-regularised logistic regression (small penalty-driven coefficients shrink to zero).
3. **Embedded, tree**: LightGBM gain importance.

Then the key question is tested honestly: does using only the top *k* features improve cross-validated AUC? The selection happens **inside** each cross-validation fold.
"""),
code("""
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from functools import partial

mi = pd.Series(mutual_info_classif(Z_tr, y_tr, random_state=C.SEED), index=names)
l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.05, random_state=C.SEED).fit(Z_tr, y_tr)
l1_imp = pd.Series(np.abs(l1.coef_[0]), index=names)
gb = gbm().fit(Z_tr, y_tr)
gb_imp = pd.Series(gb.booster_.feature_importance("gain"), index=names)
imp = pd.DataFrame({"mutual_info": mi, "L1_logistic": l1_imp, "lightgbm_gain": gb_imp})
rank = imp.rank(ascending=False)
imp["mean_rank"] = rank.mean(axis=1)
imp = imp.sort_values("mean_rank")
print("Features with exactly zero L1 coefficient:", int((l1_imp == 0).sum()), "of", len(names))
imp.head(20).round(4)
"""),
code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
for ax, col, colr in zip(axes, ["mutual_info", "L1_logistic", "lightgbm_gain"], ["#4c72b0", "#55a868", "#c0504d"]):
    s = imp[col].sort_values(ascending=False).head(15)[::-1]
    ax.barh(s.index, s.values, color=colr); ax.set_title(col)
fig.suptitle("Top 15 features under each method"); fig.tight_layout()
save(fig, "03_feature_importance_methods"); plt.show()
"""),
code("""
def kbest(k, clf):
    return Pipeline([("pre", features.build_preprocessor()),
                     ("sel", SelectKBest(partial(mutual_info_classif, random_state=C.SEED), k=k).set_output(transform="pandas")), ("clf", clf)])
ks = [5, 10, 15, 20, 30, 45, "all"]
sel_rows = []
for k in ks:
    r = {"k": k}
    for mname, mk in [("logistic regression", lr), ("LightGBM", gbm)]:
        m, s = cv_auc(kbest(k, mk())); r[mname] = m; r[mname + " sd"] = s
    sel_rows.append(r)
sel = pd.DataFrame(sel_rows).set_index("k")
sel_plot = sel.copy(); sel_plot.index = [len(names) if k == "all" else k for k in sel.index]
fig, ax = plt.subplots(figsize=(7, 4))
for mname, colr in [("logistic regression", "#55a868"), ("LightGBM", "#c0504d")]:
    ax.errorbar(sel_plot.index, sel_plot[mname], yerr=sel_plot[mname + " sd"], marker="o", label=mname, color=colr, capsize=3)
ax.set_xlabel("number of features kept (mutual-information selection inside each CV fold)"); ax.set_ylabel("CV ROC-AUC")
ax.legend(); ax.set_title("Does feature selection help?")
save(fig, "03_feature_selection_curve"); plt.show()
sel.round(4)
"""),
d("dec_selection"),

md("""
## 3.7 Dimensionality reduction with PCA
PCA is fitted on the standardised numeric block of the training data. It is used here to **understand** the structure of the data and to test whether compressing the predictors is useful. The final models keep the original, interpretable features because clinicians need to see which measurements drive a prediction. t-SNE and UMAP were not needed: the PCA view and the model results are enough for this tabular problem.
"""),
code("""
from sklearn.decomposition import PCA
num_names = [n for n in features.continuous_columns() if n in Z_tr.columns]
pca = PCA(random_state=C.SEED).fit(Z_tr[num_names])
cum = np.cumsum(pca.explained_variance_ratio_)
n80, n90 = int(np.searchsorted(cum, .8) + 1), int(np.searchsorted(cum, .9) + 1)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
axes[0].bar(range(1, 16), pca.explained_variance_ratio_[:15], color="#4c72b0"); axes[0].plot(range(1, 16), cum[:15], "o-", color="#c0504d")
axes[0].set_xlabel("component"); axes[0].set_ylabel("explained variance ratio (bars) / cumulative (line)"); axes[0].set_title("Scree plot")
scores = pca.transform(Z_tr[num_names])[:, :2]
samp = np.random.default_rng(C.SEED).choice(len(scores), 2500, replace=False)
axes[1].scatter(scores[samp, 0], scores[samp, 1], c=y_tr.values[samp], cmap="coolwarm", s=8, alpha=.6)
axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2"); axes[1].set_title("First two components (red = died within 180 d)")
load = pd.DataFrame(pca.components_[:2].T, index=num_names, columns=["PC1", "PC2"])
top_load = load.reindex(load["PC1"].abs().sort_values(ascending=False).index).head(10)
axes[2].barh(top_load.index[::-1], top_load["PC1"][::-1], color="#8172b2"); axes[2].set_title("Largest PC1 loadings")
fig.tight_layout(); save(fig, "03_pca"); plt.show()
print(f"Components needed for 80% / 90% of the variance: {n80} / {n90} (of {len(num_names)} numeric features)")
print("PC1 explains %.1f%% and PC2 %.1f%%" % (100 * pca.explained_variance_ratio_[0], 100 * pca.explained_variance_ratio_[1]))
load.reindex(load["PC2"].abs().sort_values(ascending=False).index).head(6).round(2).T
"""),
code("""
def pca_pipe(k):
    return Pipeline([("pre", features.build_preprocessor()), ("pca", PCA(n_components=k, random_state=C.SEED)), ("clf", lr())])
pc_rows = []
for k in [5, 10, 15, 20, 30]:
    m, s = cv_auc(pca_pipe(k)); pc_rows.append({"components": k, "logistic regression CV AUC": round(m, 4), "sd": round(s, 4)})
pc = pd.DataFrame(pc_rows).set_index("components")
full_lr = cv_auc(variant(lr()))
pc.loc["all features (no PCA)"] = [round(full_lr[0], 4), round(full_lr[1], 4)]
pc
"""),
d("dec_pca"),

md("""
## 3.8 Decisions and saved artefacts
"""),
d("dec_final"),
code("""
# Fit the final preprocessing on the training set only and save the processed matrices and the fitted preprocessor.
import joblib
pre = features.build_preprocessor().fit(X_tr, y_tr)
X_te, y_te = data.xy(test)
Ztr, Zte = pre.transform(X_tr), pre.transform(X_te)
Ztr.assign(**{C.TARGET: y_tr.values}).to_csv(C.PROCESSED_DIR / "train_processed.csv")
Zte.assign(**{C.TARGET: y_te.values}).to_csv(C.PROCESSED_DIR / "test_processed.csv")
C.MODELS_DIR.mkdir(exist_ok=True); joblib.dump(pre, C.MODELS_DIR / "preprocessor.joblib")
imp.round(5).to_csv(C.DOCS_DIR / "feature_importance_training.csv")
print("train matrix", Ztr.shape, "| test matrix", Zte.shape, "| NaNs:", int(Ztr.isna().sum().sum() + Zte.isna().sum().sum()))
print("saved: data/processed/train_processed.csv, test_processed.csv, models/preprocessor.joblib, docs/feature_importance_training.csv")
"""),
]
write(cells, "notebooks/02_preprocessing_eda_features.ipynb")
