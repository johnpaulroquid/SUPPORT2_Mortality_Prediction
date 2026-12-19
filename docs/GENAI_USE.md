# Generative AI use statement and demo plan

## Tools used
Claude (Anthropic) through the Claude Code command-line assistant helped with this capstone.

## What it was used for
| Area | Use |
|---|---|
| Code | Drafted and debugged the pipeline (`src/`), notebooks, the Streamlit app and the deck builders |
| Analysis | Ran experiments (ablation, tuning, SHAP, LIME, fairness audit) and checked outputs |
| Writing | Drafted notebook text, the report, the slides and the study guide, in plain language |
| Review | Cross-checked numbers in the text against executed notebook outputs |

## Human responsibility
The student chose the dataset and the problem, reviewed the work, and is responsible for the submission.
Every figure quoted in the report and slides comes from an executed notebook (`notebooks/`, `models/metrics.csv`); the narrative is regenerated from those outputs, not typed from memory. References should be verified by the student against the original sources before submission.

## Limits and checks
* AI-written text can be wrong or overconfident; numbers were verified against saved outputs and the leakage and fairness claims were tested with experiments.
* No patient-level or personal data was sent to any service; the dataset is a public research dataset.

## Demo video plan (3 to 5 minutes, to be recorded by the student)
1. Show `README.md` and the repo layout (30 s).
2. Open `notebooks/SUPPORT2_Steps1-4_Study_Guide.ipynb` and the results table (60 s).
3. Run `streamlit run app/app.py`, switch between the three presets, point out the SHAP bars and the warning banner (90 s).
4. Show one prompt and answer from the AI assistant (for example asking it to explain the fairness table) and say how you verified the answer against `notebooks/04_explainability_fairness.ipynb` (60 s).
