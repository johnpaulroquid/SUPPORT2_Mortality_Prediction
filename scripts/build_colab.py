"""Build a Google Colab version of the Steps 1-5 notebook (downloads the data, installs extras, no local paths)."""
import sys; sys.path.insert(0, "scripts")
import nbformat as nbf
from nbhelpers import md, code, write
import build_ref_style as B

cells = []
for c in B.C:
    src = c.source
    if c.cell_type == "code":
        if 'DATA_PATH = "../data/raw/support2/extracted/support2.csv"' in src:
            src = src.replace('DATA_PATH = "../data/raw/support2/extracted/support2.csv"   # change if you run the notebook from another folder',
                              'DATA_PATH = "support2.csv"                 # downloaded in the set-up cell above\nN_ITER = 30                                # random-search settings per model; use 10 for a quick run (about 3x faster)')
        src = src.replace("n_iter=30, scoring=scoring", "n_iter=N_ITER, scoring=scoring")
        if "Save the models" in src or "The production models used by the demo app" in src:
            # no local models folder in Colab: skip the comparison with saved results
            a = src.index("# The production models")
            b = src.index('order = [')
            src = src[:a] + "# (The saved models of the project repository are not used in Colab.)\n\n" + src[b:]
        cells.append(code(src))
    else:
        cells.append(md(c.source))


# ---------- APA 7 in-text citations, academic wording and a reference list (markdown cells only) ----------
REPL = [
 # title cell
 ("(the tuning cell in Step 4 takes about 3 minutes).", "(the tuning cell in Step 4 is the slowest step; see the note at the top of the notebook)."),
 ("Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics.", "Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics. The data originate from the SUPPORT study (SUPPORT Principal Investigators, 1995); the full reference list (APA 7th edition) is at the end of the notebook."),
 # Step 1
 ("so that care teams can prioritise early palliative-care review and goals-of-care discussions.", "so that care teams can prioritize early palliative-care review and goals-of-care discussions. The prediction target follows the original SUPPORT prognostic model, which estimated survival for seriously ill hospitalized adults (Knaus et al., 1995)."),
 ("so predicted risks must match observed rates.", "so predicted risks must match observed rates (Brier, 1950; Naeini et al., 2015)."),
 ("It is not a predictor but is used as a yardstick.", "It is not a predictor but is used as a yardstick (Knaus et al., 1995)."),
 ("from five US teaching hospitals, so results demonstrate a method and are not a deployable model.", "from five US teaching hospitals (SUPPORT Principal Investigators, 1995), so results demonstrate a method and are not a deployable model."),
 ("they are kept to audit fairness in Step 5.", "they are kept to audit fairness in Step 5 (Hardt et al., 2016; Obermeyer et al., 2019)."),
 # Step 2
 ("Reference: Knaus WA, Harrell FE, Lynn J, et al. (1995). The SUPPORT prognostic model: Objective estimates of survival for seriously ill hospitalized adults. *Annals of Internal Medicine, 122*, 191-203.", "The dataset derives from the SUPPORT study of 9,105 seriously ill adults at five US teaching hospitals (SUPPORT Principal Investigators, 1995); the associated prognostic model is described by Knaus et al. (1995)."),
 ("because a missing test can itself carry information.", "because a missing test can itself carry information (Little & Rubin, 2019)."),
 ("A model that used them would look better but could not be used on day 3.", "A model that used them would look better but could not be used on day 3, which is an instance of target leakage (Kaufman et al., 2012)."),
 # Step 3
 ("**inside the scikit-learn pipeline** on training data only", "**inside the scikit-learn pipeline** (Pedregosa et al., 2011) on training data only"),
 ("a **missing-value flag** for every column that has missing values.", "a **missing-value flag** for every column that has missing values (Little & Rubin, 2019)."),
 # Step 4
 ("tuned with `RandomizedSearchCV` (30 random configurations,", "tuned by randomized search (Bergstra & Bengio, 2012) with scikit-learn's `RandomizedSearchCV` (Pedregosa et al., 2011) (30 random configurations,"),
 ("| Model | Plain description |", "| Model | Description |"),
 ('| Baseline (prior) | Always predicts the average risk; the "if you cannot beat this, stop" model |', "| Baseline (prior) | Predicts the average risk for every patient; the minimum standard that any model must exceed |"),
 ("| Logistic regression | A weighted checklist; simple and transparent |", "| Logistic regression | A linear model of the log-odds; simple and transparent |"),
 ("| Random forest | Many decision trees voting |", "| Random forest | An ensemble of decision trees trained on bootstrap samples (Breiman, 2001) |"),
 ("| XGBoost and LightGBM | Trees built one after another, each correcting the previous ones |", "| XGBoost and LightGBM | Gradient-boosted trees, each correcting the errors of its predecessors (Chen & Guestrin, 2016; Friedman, 2001; Ke et al., 2017) |"),
 ("| Neural network (MLP) | Layers of small calculators |", "| Neural network (MLP) | A multilayer perceptron: layers of weighted units with non-linear activations |"),
 ("(expected calibration error 0.02 to 0.06, random forest worst)", "(expected calibration error, Naeini et al., 2015: 0.02 to 0.06, random forest worst)"),
 ("A **paired bootstrap** on the same test patients", "A **paired bootstrap** (Efron & Tibshirani, 1993) on the same test patients"),
 # Step 5
 ("were excluded; demonstrated below. Preprocessing is fitted", "were excluded (Kaufman et al., 2012); demonstrated below. Preprocessing is fitted"),
 ("so no resampling (for example SMOTE) is needed.", "so no resampling (for example SMOTE; Chawla et al., 2002) is needed."),
 ("SHAP gives each feature a signed contribution to each patient's predicted risk (log-odds). The model explained", "SHAP (Lundberg & Lee, 2017) gives each feature a signed contribution to each patient's predicted risk (log-odds); the tree-based variant computes these contributions exactly (Lundberg et al., 2020). LIME fits a simple local surrogate model around one patient (Ribeiro et al., 2016), and partial dependence (Friedman, 2001) with individual conditional expectation (ICE) curves (Goldstein et al., 2015) shows how predictions change with a single feature. The model explained"),
 ("kidney trouble push risk up", "impaired kidney function raise predicted risk"),
 ("levelling off", "leveling off"),
 ("does not guarantee fair behaviour (other variables can act as proxies and base rates differ), so outcomes are measured by group.", "does not guarantee fair behavior (other variables can act as proxies and base rates differ), so outcomes are measured by group (Hardt et al., 2016; Obermeyer et al., 2019)."),
 ('A TPR gap is the "equal opportunity" gap.', 'A TPR gap is the "equal opportunity" gap (Hardt et al., 2016).'),
 ("so that every group has the same TPR (equal opportunity).", "so that every group has the same TPR (equal opportunity; Hardt et al., 2016)."),
]
import re as _re
_md = [c for c in cells if c.cell_type == "markdown"]
for old, new in REPL:
    hits = [c for c in _md if old in c.source]
    assert len(hits) == 1, (len(hits), old[:60])
    hits[0].source = hits[0].source.replace(old, new)

REFS = """
## References

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281-305. https://jmlr.org/papers/v13/bergstra12a.html

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32. https://doi.org/10.1023/A:1010933404324

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1-3. [https://doi.org/10.1175/1520-0493(1950)078&lt;0001:VOFEIT&gt;2.0.CO;2](https://doi.org/10.1175/1520-0493%281950%29078%3C0001:VOFEIT%3E2.0.CO;2)

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321-357. https://doi.org/10.1613/jair.953

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785-794). ACM. https://doi.org/10.1145/2939672.2939785

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189-1232. https://doi.org/10.1214/aos/1013203451

Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2015). Peeking inside the black box: Visualizing statistical learning with plots of individual conditional expectation. *Journal of Computational and Graphical Statistics, 24*(1), 44-65. https://doi.org/10.1080/10618600.2014.907095

Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *Advances in Neural Information Processing Systems, 29*, 3315-3323.

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15. https://doi.org/10.1145/2382577.2382579

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*, 3146-3154.

Knaus, W. A., Harrell, F. E., Jr., Lynn, J., Goldman, L., Phillips, R. S., Connors, A. F., Jr., Dawson, N. V., Fulkerson, W. J., Jr., Califf, R. M., Desbiens, N., Layde, P., Oye, R. K., Bellamy, P. E., Hakim, R. B., & Wagner, D. P. (1995). The SUPPORT prognostic model: Objective estimates of survival for seriously ill hospitalized adults. *Annals of Internal Medicine, 122*(3), 191-203. https://doi.org/10.7326/0003-4819-122-3-199502010-00007

Little, R. J. A., & Rubin, D. B. (2019). *Statistical analysis with missing data* (3rd ed.). Wiley. https://doi.org/10.1002/9781119482260

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56-67. https://doi.org/10.1038/s42256-019-0138-9

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*, 4765-4774.

Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. In *Proceedings of the Twenty-Ninth AAAI Conference on Artificial Intelligence* (pp. 2901-2907). AAAI Press. https://doi.org/10.1609/aaai.v29i1.9602

Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. *Science, 366*(6464), 447-453. https://doi.org/10.1126/science.aax2342

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.

Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1135-1144). ACM. https://doi.org/10.1145/2939672.2939778

SUPPORT Principal Investigators. (1995). A controlled trial to improve care for seriously ill hospitalized patients: The Study to Understand Prognoses and Preferences for Outcomes and Risks of Treatments (SUPPORT). *JAMA, 274*(20), 1591-1598. https://doi.org/10.1001/jama.274.20.1591

Vanderbilt University Department of Biostatistics. (n.d.). *Vanderbilt biostatistics datasets: SUPPORT2* [Data set]. https://hbiostat.org/data
"""

intro = md("""
# SUPPORT2 capstone (Google Colab version)

This is the Colab-ready copy of the Steps 1 to 5 notebook. It downloads the dataset itself, so there is nothing to upload.

**How to run**
1. Menu: **Runtime > Run all** (or run the cells one by one). The first cell installs two extra libraries (`shap`, `lime`); everything else is already in Colab.
2. The tuning cell in Step 4 takes roughly **8 to 15 minutes** on Colab's free CPU. For a quick run, set `N_ITER = 10` in the cell that defines it (Step 2). Results will then differ slightly from the figures quoted in the text.
3. Colab may use newer library versions than the original project (scikit-learn 1.7.2, LightGBM 4.6, XGBoost 3.3, Python 3.13). The numbers written in the "Interpretation" paragraphs come from the original run, so small differences (typically in the third decimal) are possible.

Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics (n.d.). In-text citations follow APA 7th edition; the reference list is at the end of the notebook.
""")

setup = code("""
# Install the two libraries that Colab does not include, then download the dataset
!pip install -q shap lime

import os, zipfile, urllib.request
if not os.path.exists("support2.csv"):
    urllib.request.urlretrieve("https://hbiostat.org/data/repo/support2csv.zip", "support2.csv.zip")
    zipfile.ZipFile("support2.csv.zip").extractall(".")
print("support2.csv ready:", os.path.exists("support2.csv"))
""")

out = [intro, setup] + cells + [md(REFS)]
nb = nbf.v4.new_notebook(); nb.cells = out
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": [], "name": "SUPPORT2_Capstone_Colab.ipynb"}
import pathlib; pathlib.Path("colab").mkdir(exist_ok=True)
nbf.write(nb, "colab/SUPPORT2_Capstone_Colab.ipynb")
print("cells:", len(out))
