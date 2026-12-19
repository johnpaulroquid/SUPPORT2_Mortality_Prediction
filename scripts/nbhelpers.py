import nbformat as nbf
from pathlib import Path

def md(t): return nbf.v4.new_markdown_cell(t.strip("\n"))
def code(t): return nbf.v4.new_code_cell(t.strip("\n"))

def write(cells, path):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)

SETUP = '''
import sys, warnings
sys.path.insert(0, "..")          # project root, so `src` can be imported
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from src import config as C, data, features, dictionary

pd.set_option("display.max_columns", 60, "display.width", 180, "display.max_colwidth", 70)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def save(fig, name):
    fig.savefig(C.FIGURES_DIR / f"{name}.png")
'''
