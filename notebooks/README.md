# notebooks

Jupyter notebooks covering problem framing, data exploration, preprocessing, model development, evaluation, and explainability and fairness analysis for the SUPPORT2 project.

| Notebook | Content |
|---|---|
| `SUPPORT2_Capstone_Steps1-5_Complete.ipynb` | Main notebook: Steps 1 to 5 in one file, runs top to bottom in about 2 minutes |
| `01_problem_framing_and_data.ipynb` | Steps 1 and 2 |
| `02_preprocessing_eda_features.ipynb` | Step 3 |
| `03_modeling.ipynb` | Step 4 |
| `04_explainability_fairness.ipynb` | Step 5 (SHAP, LIME, PDP, fairness audit) |
| `SUPPORT2_Steps1-4_Study_Guide.ipynb` | Plain-language walkthrough |

Steps 8 and 9 (FastAPI deployment and the n8n/Ollama agent) run on a local machine, so the notebooks end with a short Steps 8 and 9 section that points to the code in `app/`, `docs/n8n/` and `docs/GENAI_USE.md`.

A Google Colab notebook that downloads the data itself is in `../colab/`, as a clean notebook and an executed copy (`SUPPORT2_Capstone_Colab_executed.ipynb`) with saved outputs.
