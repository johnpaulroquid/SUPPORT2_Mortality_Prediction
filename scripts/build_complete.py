import sys; sys.path.insert(0, "scripts")
import nbformat as nbf
from nbhelpers import md, write

def load(name):
    nb = nbf.read(f"notebooks/{name}.ipynb", 4)
    return [nbf.v4.new_code_cell(c.source) if c.cell_type == "code" else nbf.v4.new_markdown_cell(c.source) for c in nb.cells]

def part(title, name):
    return [md(f"---\n# {title}\n*(Source notebook: `notebooks/{name}.ipynb`)*")] + load(name)

cells = [md("""
# SUPPORT2 capstone: complete analysis, Steps 1 to 5 in one notebook

**Predicting 180-day mortality in seriously ill hospitalized adults from information available by study day 3.**

Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics.

| Part | Step | Content |
|---|---|---|
| A | 1 and 2 | Problem framing, data source, missing values, outliers, leakage review, data dictionary, split |
| B | 3 | Cleaning, EDA, ablations, feature selection, PCA |
| C | 4 | Tuned models, curves, SUPPORT benchmark, operating points |
| D | 5 | SHAP, LIME, PDP/ICE, imbalance, leakage, overfitting, fairness audit and mitigation |

Steps 6 (presentations) and 7 (report, repository, app, GenAI statement) are delivered as files in `reports/`, `app/` and `docs/`; see the README.

**How to run:** from the project root, first run `python -m src.train` once (about 2 minutes; it saves the tuned models that Parts C and D load), then run this notebook top to bottom (about 5 minutes). Each part has its own set-up cell.

**Headline result:** a tuned LightGBM reaches a held-out ROC-AUC of about 0.785 and matches, but does not beat, the 1995 SUPPORT model (about 0.790). The data are from 1989 to 1994, so this demonstrates a method and is not clinically validated. The model must never be used to limit treatment.
""")]
cells += part("PART A. Steps 1 and 2: problem framing and data", "01_problem_framing_and_data")
cells += part("PART B. Step 3: preprocessing, EDA and features", "02_preprocessing_eda_features")
cells += part("PART C. Step 4: tuned models and evaluation", "03_modeling")
cells += part("PART D. Step 5: explainability, risks and fairness", "04_explainability_fairness")
write(cells, "notebooks/SUPPORT2_Capstone_Steps1-5_Complete.ipynb")
