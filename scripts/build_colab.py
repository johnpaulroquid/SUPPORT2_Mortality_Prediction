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

intro = md("""
# SUPPORT2 capstone (Google Colab version)

This is the Colab-ready copy of the Steps 1 to 5 notebook. It downloads the dataset itself, so there is nothing to upload.

**How to run**
1. Menu: **Runtime > Run all** (or run the cells one by one). The first cell installs two extra libraries (`shap`, `lime`); everything else is already in Colab.
2. The tuning cell in Step 4 takes roughly **8 to 15 minutes** on Colab's free CPU. For a quick run, set `N_ITER = 10` in the cell that defines it (Step 2). Results will then differ slightly from the figures quoted in the text.
3. Colab may use newer library versions than the original project (scikit-learn 1.7.2, LightGBM 4.6, XGBoost 3.3, Python 3.13). The numbers written in the "Interpretation" paragraphs come from the original run, so small differences (typically in the third decimal) are possible.

Data obtained from http://hbiostat.org/data courtesy of the Vanderbilt University Department of Biostatistics.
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

out = [intro, setup] + cells
nb = nbf.v4.new_notebook(); nb.cells = out
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": [], "name": "SUPPORT2_Capstone_Colab.ipynb"}
import pathlib; pathlib.Path("colab").mkdir(exist_ok=True)
nbf.write(nb, "colab/SUPPORT2_Capstone_Colab.ipynb")
print("cells:", len(out))
