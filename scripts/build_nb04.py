import sys; sys.path.insert(0, "scripts")
from nbhelpers import md, code, write, SETUP
import json, pathlib
DEC = json.loads(pathlib.Path("scripts/nb04_decisions.json").read_text()) if pathlib.Path("scripts/nb04_decisions.json").exists() else {}
def d(k): return md(DEC.get(k, "*(interpretation added after the results were checked)*"))

cells = [md("""
# SUPPORT2 capstone, Step 5: explainability, risks and fairness

Goals: (1) explain **why** the model gives the predictions it does (SHAP, LIME, partial dependence and ICE); (2) examine three modelling risks: **class imbalance, leakage, overfitting**; (3) check **fairness** across sex, race, income and age, and test one mitigation.

The model analysed is the tuned **LightGBM** from Step 4, loaded from `models/lightgbm.joblib`.
"""),
code(SETUP + '''
import json, joblib
import shap
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, learning_curve, cross_val_score
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from src import evaluate as E

train, test = data.load_processed()
X_tr, y_tr = data.xy(train); X_te, y_te = data.xy(test)
pipe = joblib.load(C.MODELS_DIR / "lightgbm.joblib")
pre, clf = pipe[:-1], pipe[-1]
Z_te = pre.transform(X_te); Z_tr = pre.transform(X_tr)
p_te = pipe.predict_proba(X_te)[:, 1]
print("Test AUC of the loaded model: %.4f" % roc_auc_score(y_te, p_te))
'''),

md("## 5.1 Global explanation with SHAP\nSHAP gives each feature a signed contribution to each patient's predicted risk (in log-odds units). Averaging the absolute contributions shows overall importance; the beeswarm shows direction."),
code("""
explainer = shap.TreeExplainer(clf)
sv = explainer(Z_te)                      # shap.Explanation on the test set
vals = sv.values if sv.values.ndim == 2 else sv.values[..., 1]
imp = pd.Series(np.abs(vals).mean(0), index=Z_te.columns).sort_values(ascending=False)
print("Top 12 features by mean |SHAP|:"); print(imp.head(12).round(3).to_string())
plt.figure(); shap.summary_plot(vals, Z_te, show=False, max_display=15); plt.title("SHAP summary (test set): colour = feature value")
save(plt.gcf(), "05_shap_beeswarm"); plt.show()
"""),
code("""
fig, ax = plt.subplots(figsize=(6.5, 5)); imp.head(15)[::-1].plot.barh(ax=ax, color="#c0504d")
ax.set_xlabel("mean |SHAP value| (log-odds)"); ax.set_title("Global feature importance (SHAP)"); save(fig, "05_shap_bar"); plt.show()
sh = pd.DataFrame(vals, columns=Z_te.columns, index=Z_te.index)
grp = {"disease group": [c for c in sh if c.startswith("dzgroup_")], "cancer status": [c for c in sh if c.startswith("ca_")],
       "missing-value flags": features.indicator_output_columns(list(sh.columns))}
tot = sh.abs().sum(1).mean()
print("Share of total attribution by group of columns:", {k: f"{sh[v].abs().sum(1).mean() / tot:.0%}" for k, v in grp.items()})
"""),
d("dec_shap_global"),

md("### Local explanations: why did the model give *this* patient this risk?"),
code("""
order = np.argsort(p_te)
cases = {"highest predicted risk": order[-1], "lowest predicted risk": order[0],
         "a surprising miss (died, predicted low risk)": int(np.where(y_te.values == 1)[0][np.argmin(p_te[y_te.values == 1])])}
for title, i in cases.items():
    print(f"{title}: predicted risk {p_te[i]:.2f}, actual outcome {'died' if y_te.values[i] else 'survived'} within 180 days")
    shap.plots.waterfall(sv[i] if sv.values.ndim == 2 else sv[i, :, 1], max_display=10, show=False)
    plt.title(title); save(plt.gcf(), f"05_waterfall_{list(cases).index(title)}"); plt.show()
"""),
md("""
## 5.2 A second opinion with LIME
LIME explains one prediction by fitting a small, simple model around that patient. If SHAP and LIME point to similar drivers, we can trust the explanation more.
"""),
code("""
from lime.lime_tabular import LimeTabularExplainer
lime_ex = LimeTabularExplainer(Z_tr.values, feature_names=list(Z_tr.columns), class_names=["alive", "died"], mode="classification", random_state=C.SEED)
rows = []
for title, i in cases.items():
    e = lime_ex.explain_instance(Z_te.values[i], clf.predict_proba, num_features=8, num_samples=3000)
    lime_top = [f for f, _ in e.as_list()][:5]
    shap_top = list(pd.Series(vals[i], index=Z_te.columns).abs().sort_values(ascending=False).index[:5])
    rows.append({"patient": title, "SHAP top 5": ", ".join(shap_top), "LIME top 5 (rules)": " | ".join(lime_top)})
    if title.startswith("highest"):
        fig = e.as_pyplot_figure(); fig.tight_layout(); save(fig, "05_lime_example"); plt.show()
pd.DataFrame(rows).set_index("patient")
"""),
d("dec_lime"),

md("## 5.3 Partial dependence and ICE\nPartial dependence (PDP) shows the average effect of one feature while the others vary naturally; ICE draws one line per patient so you can see whether the average hides differences."),
code("""
feats = ["scoma", "age", "hday", "alb"]
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
sample = X_te.sample(300, random_state=C.SEED)
PartialDependenceDisplay.from_estimator(pipe, sample, feats, kind="both", ax=axes, subsample=60, random_state=C.SEED,
                                        ice_lines_kw={"color": "#9ab", "alpha": .35, "linewidth": .8}, pd_line_kw={"color": "#c0504d", "linewidth": 2.5})
for ax in axes: ax.set_ylabel("predicted risk")
fig.suptitle("ICE lines (grey) and PDP (red)"); fig.tight_layout(); save(fig, "05_pdp_ice"); plt.show()
"""),
d("dec_pdp"),

md("""
## 5.4 Modelling risks
### Class imbalance
"""),
code("""
print(f"Positive rate: {y_tr.mean():.1%} train, {y_te.mean():.1%} test -> classes are nearly balanced.")
cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
params = {k.replace("clf__", ""): v for k, v in json.load(open(C.MODELS_DIR / "model_config.json"))["lightgbm"]["best_params"].items()}
def lgb(**kw): return Pipeline([("pre", features.build_preprocessor()), ("clf", LGBMClassifier(**{**params, **kw}, n_jobs=1, random_state=C.SEED, verbose=-1))])
base = cross_val_score(lgb(), X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=5)
bal = cross_val_score(lgb(class_weight="balanced"), X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=5)
print(f"CV AUC: plain {base.mean():.4f} | class_weight='balanced' {bal.mean():.4f}")
"""),
d("dec_imbalance"),
md("### Leakage: what happens if we break the rule?\nWe deliberately add columns that the project excludes and see how the score changes. A suspiciously large jump is the signature of leakage."),
code("""
raw = data.load_raw()
def with_extra(cols):
    Xa = X_tr.join(raw.loc[X_tr.index, cols])
    num_extra = [c for c in cols]
    return Xa
res = {"clean model (what we use)": base.mean()}
for label, cols in {"+ aps, sps (pre-built prognostic scores)": ["aps", "sps"], "+ surv6m (SUPPORT model estimate)": ["surv6m"],
                    "+ avtisst, dnrday (later-stay information)": ["avtisst", "dnrday"], "+ slos (length of stay)": ["slos"]}.items():
    Xa = X_tr.join(raw.loc[X_tr.index, cols])
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    m = Pipeline([("pre", features.build_preprocessor())])
    # features.build_preprocessor ignores unknown columns, so append the extras to its output instead
    Zc = features.build_preprocessor().fit(X_tr, y_tr).transform(X_tr)
    Zx = pd.concat([Zc, Xa[cols].fillna(Xa[cols].median())], axis=1)
    s = cross_val_score(LGBMClassifier(**params, n_jobs=1, random_state=C.SEED, verbose=-1), Zx, y_tr, cv=cv, scoring="roc_auc", n_jobs=5)
    res[label] = s.mean()
pd.Series(res, name="CV AUC").round(4).to_frame()
"""),
d("dec_leakage"),
md("### Overfitting: training score vs held-out score"),
code("""
rows = []
for name in ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp"]:
    mdl = joblib.load(C.MODELS_DIR / f"{name}.joblib")
    rows.append({"model": name, "train AUC": roc_auc_score(y_tr, mdl.predict_proba(X_tr)[:, 1]), "CV AUC": pd.read_csv(C.MODELS_DIR / "metrics.csv").set_index("model").loc[name, "cv_roc_auc"],
                 "test AUC": pd.read_csv(C.MODELS_DIR / "metrics.csv").set_index("model").loc[name, "test_roc_auc"]})
ov = pd.DataFrame(rows).set_index("model"); ov["train - test"] = ov["train AUC"] - ov["test AUC"]; print(ov.round(3).to_string())
sizes, trs, vas = learning_curve(lgb(), X_tr, y_tr, cv=cv, scoring="roc_auc", train_sizes=np.linspace(.15, 1, 6), n_jobs=5, random_state=C.SEED)
fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(sizes, trs.mean(1), "o-", label="training"); ax.plot(sizes, vas.mean(1), "o-", label="validation")
ax.set_xlabel("training patients"); ax.set_ylabel("AUC"); ax.legend(); ax.set_title("Learning curve, tuned LightGBM"); save(fig, "05_learning_curve"); plt.show()
"""),
d("dec_overfit"),

md("""
## 5.5 Fairness audit
**Question:** does the model work equally well for different groups of patients? Race, income and education were **not used as predictors**, but excluding them does not guarantee fair behaviour (other variables can act as proxies, and base rates differ), so we measure outcomes by group.

**Data for the audit.** Test-set subgroups are small (for example only 16 Asian and 21 "other" patients). To get more reliable estimates we use **out-of-fold predictions for all 9,105 patients**: each patient is scored by a model that never saw them, using the tuned settings.

**Measures per group**
* AUC: does the model rank patients equally well?
* Calibration: average predicted risk vs actual death rate (a gap means the model over- or under-estimates risk for that group).
* Flag rate, true-positive rate (TPR, share of deaths flagged) and false-positive rate (FPR) when the top 20% highest-risk patients are flagged. Differences in TPR are the "equal opportunity" gap.
"""),
code("""
full = pd.concat([train, test]); Xf, yf = data.xy(full)
oof = cross_val_predict(clone(pipe), Xf, yf, cv=StratifiedKFold(5, shuffle=True, random_state=C.SEED), method="predict_proba", n_jobs=5)[:, 1]
print("Out-of-fold AUC on all patients: %.4f (n = %d)" % (roc_auc_score(yf, oof), len(yf)))
aud = full[["sex", "race", "income", "age", "edu"]].copy(); aud["y"] = yf.values; aud["p"] = oof
aud["age_band"] = pd.cut(aud.age, [0, 50, 65, 75, 120], labels=["<=50", "51-65", "66-75", ">75"])
aud["race_grp"] = aud.race.replace({"hispanic": "other groups", "asian": "other groups", "other": "other groups"}).fillna("missing")
aud["income_grp"] = aud.income.fillna("missing")
cut = np.quantile(aud.p, 0.80); aud["flag"] = aud.p >= cut     # same global rule for everyone: flag top 20%
def group_table(col, min_n=100):
    rows = []
    for g, s in aud.groupby(col, observed=True):
        if len(s) < min_n or s.y.nunique() < 2: continue
        rng = np.random.default_rng(0); b = [roc_auc_score(s.y.values[i], s.p.values[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(300))]
        rows.append({"group": g, "n": len(s), "death rate": s.y.mean(), "mean predicted": s.p.mean(), "calibration gap": s.p.mean() - s.y.mean(),
                     "AUC": roc_auc_score(s.y, s.p), "AUC 95% low": np.quantile(b, .025), "AUC 95% high": np.quantile(b, .975),
                     "flag rate": s.flag.mean(), "TPR": s.flag[s.y == 1].mean(), "FPR": s.flag[s.y == 0].mean(), "precision": s.y[s.flag].mean()})
    return pd.DataFrame(rows).set_index("group")
tabs = {c: group_table(c) for c in ["sex", "race_grp", "income_grp", "age_band"]}
for c, t in tabs.items(): print(f"\\n=== {c} ==="); print(t.round(3).to_string())
"""),
code("""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
allt = pd.concat({c: t for c, t in tabs.items()}); lab = [f"{a}: {b}" for a, b in allt.index]
yy = np.arange(len(allt))[::-1]
axes[0].errorbar(allt["AUC"], yy, xerr=[allt["AUC"] - allt["AUC 95% low"], allt["AUC 95% high"] - allt["AUC"]], fmt="o", color="#4c72b0"); axes[0].set_title("AUC by group (95% interval)")
axes[1].barh(yy, allt["calibration gap"], color="#8172b2"); axes[1].axvline(0, color="k"); axes[1].set_title("Calibration gap: mean predicted minus actual death rate")
axes[2].barh(yy - .2, allt["TPR"], .4, label="TPR (deaths flagged)", color="#c0504d"); axes[2].barh(yy + .2, allt["FPR"], .4, label="FPR", color="#999"); axes[2].legend(); axes[2].set_title("Top-20% flag rule: TPR and FPR")
for ax in axes: ax.set_yticks(yy); ax.set_yticklabels(lab if ax is axes[0] else [])
fig.tight_layout(); save(fig, "05_fairness_groups"); plt.show()
gaps = pd.DataFrame({c: {"max AUC gap": t.AUC.max() - t.AUC.min(), "max TPR gap": t.TPR.max() - t.TPR.min(), "max FPR gap": t.FPR.max() - t.FPR.min(),
                         "max |calibration gap|": t["calibration gap"].abs().max()} for c, t in tabs.items()}).T.round(3); gaps
"""),
d("dec_fair_results"),

md("### Could the model be using race, income or education indirectly? (proxy check)\nIf the allowed features can predict a sensitive attribute well, they act as proxies. AUC 0.5 means no ability to predict it."),
code("""
Zf = features.build_preprocessor().fit(Xf, yf).transform(Xf)
rows = []
for label, target in {"Black vs others (race)": (aud.race == "black").astype(int), "income below $11k (known only)": (aud.income == "under $11k").astype(int)}.items():
    m = aud.income.notna() if "income" in label else aud.race.notna()
    s = cross_val_score(LogisticRegression(max_iter=2000, C=.3), Zf[m.values], target[m], cv=cv, scoring="roc_auc", n_jobs=5)
    rows.append({"sensitive attribute": label, "AUC of predicting it from model features": s.mean()})
pd.DataFrame(rows).set_index("sensitive attribute").round(3)
"""),
code("""
# Does adding the sensitive columns change accuracy? (if not, excluding them costs nothing)
Xs = Xf.join(full[["race", "income", "edu"]])
Zs = pd.concat([Zf, pd.get_dummies(Xs[["race", "income"]].fillna("missing")).astype(float), Xs[["edu"]].fillna(Xs.edu.median())], axis=1)
a1 = cross_val_score(LGBMClassifier(**params, n_jobs=1, random_state=C.SEED, verbose=-1), Zf, yf, cv=cv, scoring="roc_auc", n_jobs=5).mean()
a2 = cross_val_score(LGBMClassifier(**params, n_jobs=1, random_state=C.SEED, verbose=-1), Zs, yf, cv=cv, scoring="roc_auc", n_jobs=5).mean()
print(f"CV AUC without race/income/education: {a1:.4f}  |  with them: {a2:.4f}  (difference {a2 - a1:+.4f})")
"""),
d("dec_proxy"),

md("""
### Mitigation experiment: group-specific cut-offs
The simplest post-processing fix keeps the model unchanged and chooses a **separate cut-off for each group** so that every group has the **same TPR** (equal opportunity). We test this on the group with the largest TPR gap. Cut-offs are chosen on one half of the patients and evaluated on the other half to avoid fooling ourselves.
"""),
code("""
col = gaps["max TPR gap"].idxmax(); print("Largest TPR gap is for:", col)
t = tabs[col]; print(t[["n", "TPR", "FPR", "flag rate"]].round(3).to_string())
rng = np.random.default_rng(C.SEED); half = rng.random(len(aud)) < .5
A, B = aud[half], aud[~half]
valid = [g for g in t.index]
target_tpr = A[A.y == 1].flag.mean()                              # overall TPR on the fitting half
thr = {}
for g in valid:
    s = A[(A[col] == g) & (A.y == 1)]
    thr[g] = np.quantile(s.p, 1 - target_tpr)                      # cut-off that gives this group the overall TPR
def report(df, rule):
    out = {}
    for g in valid:
        s = df[df[col] == g]; f = rule(s, g)
        out[g] = {"n": len(s), "TPR": f[s.y == 1].mean(), "FPR": f[s.y == 0].mean(), "flag rate": f.mean(), "precision": s.y[f].mean()}
    return pd.DataFrame(out).T
single = report(B, lambda s, g: s.p >= np.quantile(A.p, .8)); grp = report(B, lambda s, g: s.p >= thr[g])
print("\\nEvaluated on held-out half.  One cut-off for everyone:"); print(single.round(3).to_string())
print("\\nGroup-specific cut-offs (equal opportunity):"); print(grp.round(3).to_string())
print({"TPR gap before": round(single.TPR.max() - single.TPR.min(), 3), "TPR gap after": round(grp.TPR.max() - grp.TPR.min(), 3),
       "FPR gap before": round(single.FPR.max() - single.FPR.min(), 3), "FPR gap after": round(grp.FPR.max() - grp.FPR.min(), 3),
       "overall flag rate before": round(float(B.p.ge(np.quantile(A.p, .8)).mean()), 3), "after": round(float(np.mean([grp.loc[g, 'flag rate'] * grp.loc[g, 'n'] for g in valid]) * len(valid) / len(B)), 3)})
"""),
d("dec_mitigation"),

md("## 5.6 Step 5 summary and limits"),
d("dec_summary"),
]
write(cells, "notebooks/04_explainability_fairness.ipynb")
