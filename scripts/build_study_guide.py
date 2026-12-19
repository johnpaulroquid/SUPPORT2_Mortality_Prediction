import sys; sys.path.insert(0, "scripts")
from nbhelpers import md, code, write, SETUP

cells = [md("""
# SUPPORT2 capstone: Steps 1 to 4 in plain language (study guide)

**Who this is for:** you, when you need to *understand* and *explain* the project, not just run it.
**How to use it:** read the grey text, run each code cell, and read the short "In plain words" box after each result.
Everything in one notebook: **1. the question, 2. the data, 3. getting the data ready, 4. building and judging models.**

### The whole project in four sentences
1. Hospitals have very sick patients and limited time from specialist teams.
2. We use information from a patient's **first three days** in hospital to estimate the chance they will **die within 180 days (about 6 months)**.
3. That estimate could help decide **who gets a palliative-care / goals-of-care conversation first**.
4. We check honestly whether our computer models do this well, and compare them to the original 1995 SUPPORT study model.

### Mini glossary (come back here any time)
| Word | Plain meaning |
|---|---|
| **Feature / predictor** | One piece of information about a patient (age, blood pressure...) |
| **Target / label** | The thing we want to predict (died within 180 days: yes/no) |
| **Classification** | Predicting a category (yes/no) rather than a number |
| **Training set / test set** | Patients the model learns from, and patients kept in a locked drawer to give an honest exam at the end |
| **Cross-validation (CV)** | Practice exams *inside* the training set: split it into 5 parts, learn on 4, test on the 5th, rotate |
| **Leakage** | Accidentally giving the model information that already contains the answer (like handing a student the answer key) |
| **Overfitting** | Memorising the practice questions instead of learning the subject: great practice score, poor real score |
| **Hyperparameters / tuning** | Settings you choose before learning (like how many study hours); tuning means trying many settings and keeping the best |
| **Pipeline** | A fixed recipe of steps (clean, fill gaps, scale, model) applied in the same order every time |
"""),
code(SETUP + '''
import json, joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve
from lightgbm import LGBMClassifier
from src import evaluate as E
print("Ready.")
'''),

md("""
---
# PART 1. The question (Step 1)

### 1.1 What are we predicting, and why would anyone care?
Doctors must decide how aggressively to treat a very sick patient and *when to start sensitive conversations about goals of care*. Specialist time is limited, and doctors' own guesses about survival are imperfect. A **transparent risk estimate** can help the team decide **whom to see first**. It supports the doctor; it never replaces the doctor.

**Our exact question:** *Using only information available by day 3 of the hospital stay, what is the probability that this patient dies within 180 days?*

* This is a **binary classification** problem: the answer is yes (died within 180 days) or no.
* We want a **probability** (for example "72% risk"), not only yes/no, because a ranked list is more useful than a verdict.

### 1.2 How do we judge "good"? (the metrics, explained)
| Metric | Plain meaning | Good value |
|---|---|---|
| **ROC-AUC** | Take one patient who died and one who survived at random. How often does the model give the higher risk to the one who died? | 0.5 = coin flip, 1.0 = perfect |
| **PR-AUC** | How well can the model find patients who die without raising too many false alarms | Higher is better; compare with the death rate (47%) |
| **Brier score** | Average squared distance between predicted probability and what happened (0 or 1). A "do-not-know" model that always says 47% scores 0.249 | Lower is better |
| **Calibration** | When the model says "70%", do about 70 in 100 such patients really die? | Points near the diagonal line |
| **Precision** | Of the patients we flag, how many truly die | Higher is better |
| **Recall** | Of all patients who die, how many did we flag | Higher is better |
| **Top-20% precision/recall** | If the team can only review the 20% highest-risk patients, how good is that list | Matches real capacity |

### 1.3 Business KPIs (what a hospital would track; *not measured here*)
Share of patients who die that get reviewed early (recall in top 20%); share of reviews that go to truly high-risk patients (precision); time to a goals-of-care conversation; non-beneficial intensive treatment near end of life; clinician alert burden; clinician trust.
"""),

code("""
# Let's PROVE what AUC means instead of just trusting the definition.
# We use the saved best model's test predictions (the model never saw these patients).
train, test = data.load_processed()
X_te, y_te = data.xy(test)
pred = pd.read_csv(C.MODELS_DIR / "test_predictions.csv", index_col="row")
p = pred["lightgbm"].values; y = y_te.values

rng = np.random.default_rng(0)
died = np.where(y == 1)[0]; lived = np.where(y == 0)[0]
i, j = rng.choice(died, 100_000), rng.choice(lived, 100_000)
share = np.mean(p[i] > p[j]) + 0.5 * np.mean(p[i] == p[j])
print(f"In 100,000 random (died, survived) pairs, the model gave the HIGHER risk to the patient who died {share:.1%} of the time.")
print(f"The official ROC-AUC computed by scikit-learn is {roc_auc_score(y, p):.3f}.  Same idea, same number (up to sampling noise).")
"""),
md("**In plain words:** an AUC around 0.78 means that if you compare a patient who died with one who survived, the model ranks them correctly roughly 4 times out of 5. Useful, but far from a crystal ball."),

md("""
---
# PART 2. The data (Step 2)

### 2.1 Where it comes from
SUPPORT2: 9,105 seriously ill adults in 5 US hospitals (1989 to 1994). Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics (also on UCI, dataset 880).
Reference: Knaus WA, Harrell FE, Lynn J, et al. (1995). The SUPPORT prognostic model. *Annals of Internal Medicine, 122*, 191-203.
"""),
code("""
raw = data.load_raw()
y_all = data.make_target(raw)
print(f"{len(raw):,} patients, {raw.shape[1]} columns, {raw.duplicated().sum()} duplicate rows")
print(f"Died within 180 days: {y_all.sum():,} patients = {y_all.mean():.1%}  (so the two groups are fairly balanced)")
print(f"Survivors followed for less than 180 days (who would make the label uncertain): {int(((raw.death == 0) & (raw.d_time < 180)).sum())}")
raw[["age", "sex", "dzgroup", "meanbp", "hrt", "alb", "scoma", "death", "d_time"]].head()
"""),
md("""
**The target** is built from two columns: `death` (did the patient die at any point in follow-up) and `d_time` (days until death or last contact). Target = 1 if `death == 1` and `d_time <= 180`. Because every survivor was followed for at least 344 days, nobody is "lost" before day 180, so the label is exact.

### 2.2 Missing values: why so many blanks?
Many lab tests are only done when a doctor thinks they are needed, so blanks are common. They are not always "random": a missing test can itself hint at how sick someone is.
"""),
code("""
miss = raw[C.BASE_FEATURES].isna().mean().mul(100).sort_values(ascending=False)
miss = miss[miss > 0]
fig, ax = plt.subplots(figsize=(7, 4)); ax.barh(miss.index[::-1], miss.values[::-1], color="#c0504d")
ax.set_xlabel("% missing"); ax.set_title("Missing values in the predictors we use"); plt.show()
a = y_all[raw.adlp.isna()].mean(); b = y_all[raw.adlp.notna()].mean()
print(f"Example of informative missingness: death rate is {a:.0%} when the patient-reported daily-living score (adlp) is missing, but {b:.0%} when it is recorded.")
"""),
md("""
### 2.3 Outliers and impossible values
A living patient cannot have a heart rate or blood pressure of exactly 0; those are recording codes for "not measured". Some other values are extreme but possible (bilirubin up to 63). We treat the impossible zeros as missing and soften the extreme values later (Part 3).
"""),
code("""
zeros = {c: int((raw[c] == 0).sum()) for c in ["meanbp", "hrt", "resp", "wblc", "glucose"]}
print("Zeros that cannot be real measurements:", zeros)
print("Biggest values:", raw[["wblc", "bili", "crea", "bun", "urine"]].max().to_dict())
"""),
md("""
### 2.4 Leakage: the most important idea in this project
Imagine predicting who will pass an exam, and one of your input columns is the *final exam mark*. The model looks brilliant but is useless, because you only know the final mark **after** the exam. In our data, many columns are only known **after day 3**, or already **contain the outcome**.
We removed them from the predictors:
"""),
code("""
why = {"death, d_time, hospdead": "the outcome itself or part of it",
       "slos": "length of stay: known only at discharge",
       "sfdm2": "disability measured at 2 months",
       "charges, totcst, totmcst": "hospital costs keep growing after day 3",
       "avtisst": "average treatment intensity over days 3 to 25",
       "dnr, dnrday": "do-not-resuscitate orders may come after day 3",
       "aps, sps": "ready-made prognostic scores (we want to build our own)",
       "surv2m, surv6m, prg2m, prg6m": "existing survival estimates (model or physician): kept only as a comparison"}
pd.Series(why, name="why excluded").to_frame()
"""),
md("""
**Also left out on purpose:** `race`, `income` and `education`. Not because they are unimportant, but because we do not want the model to use them to judge a patient. We keep them aside so that in Step 5 we can *check whether the model treats these groups fairly*.

### 2.5 Split once, then lock the drawer
We split patients **80% train / 20% test** (same death rate in both, fixed random seed so it is repeatable). The test set is used **only once at the very end**.
"""),
code("""
tr, te = data.load_processed()
print(f"train {len(tr):,} patients | test {len(te):,} patients | death rate {tr[C.TARGET].mean():.3f} vs {te[C.TARGET].mean():.3f} | patients in both: {len(set(tr.index) & set(te.index))}")
print(f"Predictors used: {len(C.BASE_FEATURES)} (3 categories: {C.CATEGORICAL}; 2 yes/no: {C.BINARY_BASE}; {len(C.CONTINUOUS_BASE)} numbers/scores)")
"""),

md("""
---
# PART 3. Getting the data ready (Step 3)

Models are fussy eaters: they cannot take blanks, and they get confused when one column is in the thousands (urine output) and another is 0 to 7 (daily-living score). Preprocessing is the **kitchen prep** before cooking.

| Step | What | Why (plain) |
|---|---|---|
| 1. Fix impossible zeros | 0 becomes "missing" | A zero heart rate is a code, not a measurement |
| 2. Log-transform skewed labs | squeeze very long right tails | So a few extreme patients do not dominate |
| 3. **Winsorise** | clip the extreme 0.5% at each end | Keeps the patient, limits the extreme value's pull |
| 4. Fill blanks with the **median** + add a **missing flag** | typical value plus "this was blank" marker | Model can still use the fact that a test was not done |
| 5. **Scale** (mean 0, spread 1) | put all numbers on one ruler | Needed by logistic regression and neural nets |
| 6. **One-hot encode** categories | each category becomes its own yes/no column | Models need numbers, not words |
| 7. **Domain features** | shock index (heart rate / blood pressure), clinical danger flags | Things a doctor would recognise |

All of this "learns" from the **training part only** (inside a pipeline), so nothing leaks from the test set.
"""),
code("""
X_tr, y_tr = data.xy(tr)
pre = features.build_preprocessor().fit(X_tr, y_tr)
Z = pre.transform(X_tr)
print(f"Before: {X_tr.shape[1]} columns with blanks and mixed scales.  After: {Z.shape[1]} columns, {int(Z.isna().sum().sum())} blanks.")
names = list(Z.columns)
print("Missing-flag columns:", len(features.indicator_output_columns(names)), "| engineered columns:", len(features.engineered_output_columns(names)))
before = X_tr[["urine", "meanbp"]].describe().loc[["mean", "std"]].round(1)
after = Z[["urine", "meanbp"]].describe().loc[["mean", "std"]].round(2)
print("\\nUrine output and blood pressure BEFORE (very different scales):"); print(before)
print("\\n...and AFTER scaling (same ruler):"); print(after)
"""),
md("### 3.1 Did our choices actually help? (the 'ablation' idea)\nAblation = remove one ingredient and see if the dish gets worse. We use **5-fold cross-validation** on training data only, with a simple model (logistic regression) and a stronger one (LightGBM)."),
code("""
cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
def cv_auc(pipe):
    s = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=5); return s.mean(), s.std()
def lr(): return LogisticRegression(max_iter=3000, C=0.5, random_state=C.SEED)
def gbm(): return LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=40, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.7, n_jobs=1, random_state=C.SEED, verbose=-1)
eng = features.engineered_output_columns(names); ind = features.indicator_output_columns(names)
def variant(clf, drop=(), nf=False):
    steps = [("pre", features.build_preprocessor(nf))]
    if drop: steps.append(("drop", features.DropCols(list(drop))))
    return Pipeline(steps + [("clf", clf)])
rows = {}
for label, kw in {"Full recipe (what we use)": {}, "Without domain features": {"drop": eng},
                  "Without missing flags": {"drop": ind}, "SUPPORT 'normal value' fill instead of median": {"nf": True}}.items():
    rows[label] = {"logistic regression": cv_auc(variant(lr(), **kw)), "LightGBM": cv_auc(variant(gbm(), **kw))}
abl = pd.DataFrame({k: {m: f"{v[0]:.3f} (+/- {v[1]:.3f})" for m, v in d.items()} for k, d in rows.items()}).T
abl
"""),
md("""
**In plain words:** the "+/-" is how much the score wobbles from fold to fold. Differences smaller than the wobble are noise.
* Removing the **missing flags** is the one change that clearly hurts. Keep them.
* The **domain features** barely change accuracy. We keep them anyway because doctors can read them.
* The "normal value" fill-in is slightly worse than median-plus-flag, so we use the median.

### 3.2 Which features matter? (EDA + feature selection)
Single-variable AUC asks: if I used *only this one column*, how well could I rank patients?
"""),
code("""
cl = features.ClinicalCleaner().transform(X_tr)
uni = {}
for c in features.continuous_columns() + features.binary_columns():
    v = cl[c]; m = v.notna()
    if m.sum() > 100 and v[m].nunique() > 1: uni[c] = roc_auc_score(y_tr[m], v[m])
uni = pd.Series(uni); top = (uni - .5).abs().sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(6, 3.8)); ax.barh(top.index[::-1], uni[top.index][::-1], color="#4c72b0"); ax.axvline(.5, color="k", ls=":")
ax.set_xlabel("single-variable AUC (0.5 = no information)"); ax.set_title("Strongest single predictors"); plt.show()
dz = y_tr.groupby(X_tr.dzgroup).mean().sort_values(ascending=False)
print("Death rate by disease group:"); print((dz * 100).round(0).astype(int).astype(str).add("%").to_string())
"""),
md("""
**In plain words:** no single column is strong (the best are around 0.6). The model's skill comes from **combining many weak signals**, like a detective piecing together small clues. Coma score, daily-living ability, age and the disease group (coma, cancers with organ failure are the worst) stand out.

**Feature selection** = keeping only the most useful columns. We tested it honestly (selection done inside each CV fold):
"""),
code("""
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from functools import partial
def kbest(k, clf):
    return Pipeline([("pre", features.build_preprocessor()),
                     ("sel", SelectKBest(partial(mutual_info_classif, random_state=C.SEED), k=k).set_output(transform="pandas")), ("clf", clf)])
res = {}
for k in [10, 20, 30, 45, "all"]:
    res[k] = cv_auc(kbest(k, lr()))[0]
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.plot([str(k) for k in res], list(res.values()), "o-", color="#c0504d")
ax.set_xlabel("number of features kept"); ax.set_ylabel("CV AUC (logistic regression)"); ax.set_title("More features = better, no sweet spot"); plt.show()
print({str(k): round(float(v), 3) for k, v in res.items()})
"""),
md("**In plain words:** accuracy keeps rising as we keep more features, so cutting features only loses information. We keep all and let the model's built-in regularisation (a gentle penalty against over-complicated answers) handle noise."),
md("### 3.3 PCA: squashing many columns into a few"),
code("""
from sklearn.decomposition import PCA
numc = [n for n in features.continuous_columns() if n in Z.columns]
pca = PCA(random_state=C.SEED).fit(Z[numc]); cum = np.cumsum(pca.explained_variance_ratio_)
print(f"First component captures only {pca.explained_variance_ratio_[0]:.1%} of the variation. Need {int(np.searchsorted(cum, .8) + 1)} components for 80% and {int(np.searchsorted(cum, .9) + 1)} for 90% (out of {len(numc)}).")
pc = Pipeline([("pre", features.build_preprocessor()), ("pca", PCA(n_components=20, random_state=C.SEED)), ("clf", lr())])
print(f"Logistic regression on 20 PCA components: CV AUC {cv_auc(pc)[0]:.3f}  vs  on original features: {cv_auc(variant(lr()))[0]:.3f}")
"""),
md("""
**In plain words:** PCA is like summarising a 24-chapter book into 5 pages. It works when chapters repeat each other. Here the columns carry mostly *different* information, so the summary loses too much (accuracy drops) and is harder for clinicians to read. We **use PCA only to understand the data**, not in the final models.
"""),

md("""
---
# PART 4. Building and judging models (Step 4)

### 4.1 The contestants (in everyday language)
| Model | Think of it as |
|---|---|
| **Baseline** | Always guess the average risk (47%). The "if you can't beat this, stop" model |
| **Logistic regression** | A weighted checklist: each fact adds or subtracts points. Simple, transparent |
| **Random forest** | A large panel of decision trees voting. Each tree is a flowchart of yes/no questions |
| **XGBoost / LightGBM** | Trees built one after another, each fixing the mistakes of the previous ones. Usually the strongest on spreadsheet-style data |
| **Neural network (MLP)** | Layers of tiny calculators. Powerful, but needs lots of data to shine |

**Tuning:** each model has settings. We randomly tried 30 settings per model, scored each with 5-fold CV, and kept the best. **Nobody looked at the test set while tuning.**
"""),
code("""
m = pd.read_csv(C.MODELS_DIR / "metrics.csv").set_index("model")
order = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp", "baseline_prior"]
t = m.loc[order, ["cv_roc_auc", "cv_roc_auc_sd", "test_roc_auc", "test_roc_auc_lo", "test_roc_auc_hi", "test_pr_auc", "test_brier"]].round(3)
t.columns = ["practice AUC (CV)", "CV wobble", "FINAL AUC (test)", "test 95% low", "test 95% high", "PR-AUC", "Brier"]
t
"""),
md("""
**In plain words**
* The **practice score (CV)** and the **final exam (test)** are close, so the models are *not* memorising the training data (no serious overfitting).
* The three tree-based models are the best and nearly identical; logistic regression and the neural network are a bit behind.
* The 95% interval shows the final-exam score is uncertain by roughly plus or minus 0.02 because the test set has only 1,821 patients. Tiny differences are not meaningful.
* All models beat the baseline's Brier score of 0.249 by a clear margin.
"""),
code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
colors = dict(zip(order, ["#4c72b0", "#55a868", "#dd8452", "#c0504d", "#8172b2", "#999999"]))
for k in order[:-1]:
    f, tp, _ = roc_curve(y_te, pred[k]); axes[0].plot(f, tp, color=colors[k], label=k)
    fo, mp = calibration_curve(y_te, pred[k], n_bins=10, strategy="quantile"); axes[2].plot(mp, fo, "o-", color=colors[k], ms=4, label=k)
sup = 1 - test.bench_surv6m; mk = sup.notna()
f, tp, _ = roc_curve(y_te[mk], sup[mk]); axes[0].plot(f, tp, "k--", label="SUPPORT 1995 model")
axes[0].plot([0, 1], [0, 1], ":", c="grey"); axes[0].set_title("ROC: higher and further left is better"); axes[0].legend(fontsize=8)
axes[0].set_xlabel("false alarm rate"); axes[0].set_ylabel("share of deaths found")
axes[1].hist([pred["lightgbm"][y_te == 0], pred["lightgbm"][y_te == 1]], bins=25, label=["survived", "died"], color=["#55a868", "#c0504d"], stacked=False)
axes[1].set_title("LightGBM risk scores: do the two groups separate?"); axes[1].legend(); axes[1].set_xlabel("predicted risk")
axes[2].plot([0, 1], [0, 1], ":", c="grey"); axes[2].set_title("Calibration: close to the dotted line = honest probabilities")
axes[2].set_xlabel("predicted risk"); axes[2].set_ylabel("actual death rate"); axes[2].legend(fontsize=7)
fig.tight_layout(); plt.show()
"""),
md("""
**In plain words**
* **Left (ROC):** all models sit well above the diagonal coin-flip line, and the tree models almost trace the 1995 SUPPORT model.
* **Middle:** the "died" and "survived" risk scores overlap a lot but are shifted. That overlap is why AUC is around 0.78, not 0.95. Medicine at day 3 is genuinely uncertain.
* **Right (calibration):** predictions track the diagonal reasonably well, meaning "70%" really does mean about 70 in 100.

### 4.2 Did we beat the 1995 SUPPORT model?
To compare fairly we use a **paired bootstrap**: re-draw the test patients thousands of times and see whether the AUC gap stays on one side of zero. If the interval contains 0, the gap could be luck.
"""),
code("""
mk = test.bench_surv6m.notna().values
yb, pb = y_te.values[mk], (1 - test.bench_surv6m.values[mk])
rows = []
for k in ["lightgbm", "xgboost", "random_forest", "mlp"]:
    d, (lo, hi) = E.paired_bootstrap_diff(yb, pred[k].values[mk], pb)
    rows.append({"model": k, "model AUC": roc_auc_score(yb, pred[k].values[mk]), "SUPPORT AUC": roc_auc_score(yb, pb),
                 "difference": d, "low": lo, "high": hi, "clearly different?": "yes" if (lo > 0 or hi < 0) else "no, could be luck"})
pd.DataFrame(rows).set_index("model").round(3)
"""),
md("""
**In plain words:** our best models **match** the 1995 SUPPORT model (differences are within the noise), they do not beat it. That is an honest, respectable result, and expected: the SUPPORT model also used a physiology score we deliberately excluded. In the report say *"comparable to the established benchmark"*, never *"better"*.

### 4.3 From probability to action: who do we flag?
A hospital needs a **rule**, so we show two ways to turn risk into action for the best model, **LightGBM** (picked by CV score, not by peeking at the test set).
"""),
code("""
rows = []
for f in [0.1, 0.2, 0.3, 0.5]:
    s = E.top_fraction_stats(y, p, f); rows.append({"team reviews the highest-risk": f"{int(f*100)}% of patients", "of those, share who really die (precision)": s["precision"], "share of all deaths found (recall)": s["recall"]})
print(f"Overall, {y.mean():.0%} of these patients die within 180 days.")
pd.DataFrame(rows).set_index("team reviews the highest-risk").round(2)
"""),
md("""
**In plain words:** the list is **very accurate at the top** (the top 10% to 20% are overwhelmingly patients who do die) but a small team that can only review 10-20% will still **miss most** people who eventually die. Reviewing more people raises coverage but lowers accuracy. Which balance is right is a **clinical and resource decision**, not something the model can decide.

### 4.4 Is the saved model really the one we evaluated?
"""),
code("""
best = joblib.load(C.MODELS_DIR / "lightgbm.joblib")
print("Reloaded model's test AUC:", round(roc_auc_score(y_te, best.predict_proba(X_te)[:, 1]), 4), "| saved metrics file says:", round(m.loc["lightgbm", "test_roc_auc"], 4))
print("Saved in models/:", sorted(f.name for f in C.MODELS_DIR.glob("*.joblib")))
"""),

md("""
---
# Cheat sheet: how to explain this out loud

**One-minute pitch.** "We used information from the first three days in hospital to estimate each seriously ill patient's chance of dying within six months, so teams can decide whom to talk to first. We removed anything that was only known later, so the model can't cheat. After cleaning the data, we tuned five model types and tested them once on a locked-away 20% of patients. The best, LightGBM, ranks patients correctly about 78 to 79% of the time, which is on par with the famous 1995 SUPPORT model. It is meant to support doctors, not replace them."

**Likely questions and plain answers**
| Question | Answer |
|---|---|
| Why not use all columns? | Some contain the answer or are only known later (leakage), so results would look great and be meaningless |
| Why keep race/income/education out? | To avoid the model using them to judge patients; we keep them to *test fairness* in Step 5 |
| Why is AUC only about 0.78? | Early in a stay, outcomes are genuinely uncertain; even the original SUPPORT model and doctors score about the same |
| How do you know it is not overfitted? | Practice (CV) and final (test) scores are close, and the test set was used once |
| Why LightGBM and not the neural network? | Best CV score and (joint-best) Brier score; neural nets need much more data. XGBoost would be just as good |
| Why median fill plus missing flags? | Tested against alternatives; the flags clearly helped because a missing test carries information |
| Did you beat the benchmark? | No, we match it. Differences are within noise |
| What are the limits? | 1989-1994 data from 5 US hospitals; practice and patients have changed; decision support only |
| What is next? | Step 5: explain predictions (SHAP) and check fairness across groups |
"""),
]
write(cells, "notebooks/SUPPORT2_Steps1-4_Study_Guide.ipynb")
