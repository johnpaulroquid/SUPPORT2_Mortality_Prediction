# Generative AI use statement (Step 9)

## 1. AI coding tools used for development
AI coding assistants, **Claude (Anthropic, used through Claude Code) and Antigravity**, were used to assist with this project. They helped with:

* **Improving the model:** drafting and debugging the pipeline in `src/`, designing the cross-validated random-search tuning, the leakage experiments, the calibration, SHAP/LIME/PDP and fairness analyses, and the checks that the saved models reproduce the reported metrics.
* **Deployment:** writing and testing the FastAPI service (`app/api.py`, `src/serving.py`, `tests/`), the Streamlit demo, the Dockerfile, the MLflow logging and the n8n agent workflows (`docs/n8n/`).
* **Documentation:** drafting the report, the two decks and the repository documents, and checking references.

The author chose the dataset and the problem, directed every step, reviewed the results, and is responsible for the code, the numbers and the conclusions. The AI tools were assistants, not authors of record.

## 2. GenAI inside the deployed product (optional Step 9)
A clinician-facing chat agent was built in **n8n** (`docs/n8n/`). It is a thin language layer over the validated API; the prediction itself always comes from the LightGBM model.

| Part | What it does |
|---|---|
| Chat trigger | A chat window where a case is described in plain language |
| AI agent | Extracts the day-3 fields, asks for missing required ones, calls the API, explains the result |
| `predict_risk` tool | `POST /predict` on the local FastAPI service |
| `get_model_info` tool | `GET /model-info` for questions about the model |
| Memory | Last 12 messages of the chat session |

### Why a local Ollama model (`qwen2.5:7b`)
1. **Privacy:** the case text stays on the computer. Nothing is sent to a cloud service, which matters for anything that looks like patient information, even in a demonstration.
2. **No account, key or cost:** it can be reproduced by anyone with a laptop; no API key has to be created, stored or leaked. (No key is stored in this repository.)
3. **Fit for the task:** the language model only has to extract fields and phrase an explanation. It does not predict. A 7B model (4.7 GB) runs on a 16 GB laptop and supports tool calling, which the agent needs.
4. **Reproducibility:** a pinned open-weight model gives repeatable behaviour at temperature 0, unlike a hosted model that can change without notice.

A second workflow uses Anthropic Claude (`claude-sonnet-5-5`) for readers who have an API key. It imports cleanly but was **not run end to end**, because that needs the author's own key.

### Guardrails built into the agent
* Risk figures come only from the API response; the agent must not compute or adjust risk.
* It extracts only values the user stated and asks for the missing required fields; optional fields are never demanded.
* The API validates every field against clinical ranges (HTTP 422), so a wrong or invented value is rejected, and the agent lists the **exact values sent** so the user can check them.
* Every estimate carries the notice "Research demonstration only. Not clinically validated (data from 1989-1994). Advisory only: never use this to make or limit treatment decisions."
* It refuses to recommend limiting treatment, to state a prognosis as fact, or to use race, income or education (the API does not accept them).

### Test results and known weaknesses
`docs/n8n/check_local_agent.py` and a call to the running n8n chat endpoint were used to test the local agent:

* Complete case descriptions: the fields were extracted correctly and the risk matched the API (high-risk example 88.4%).
* Incomplete descriptions: the 7B model sometimes filled blanks with 0; the API's range check rejected these and the agent reported it. Changing the prompt fixed one failure and caused another, so the prompt was frozen at the best version.
* One ambiguous phrase ("colon cancer, not metastatic") was mapped to `ca: no`, which is arguable.

So the agent is adequate for a demonstration on complete descriptions. For anything beyond that it would need a stronger model, or a fixed extract, check-all-fields, then call pipeline instead of a free-form agent, plus clinical review.

## 3. Checks and limits
* AI-generated code and text can be wrong, so results were verified against saved outputs (`notebooks/`, `models/metrics.csv`); 14 automated tests check the API and that the saved model reproduces the held-out ROC-AUC (0.785).
* Leakage and fairness claims were tested with experiments, not asserted.
* References were checked against the publishers' records (DOI registry and proceedings pages).
* No patient-level or personal data was sent to any outside service. The dataset is a public research dataset; the local language model runs offline once downloaded; the author's name and e-mail are not in any prompt or file sent out.
* The model is a research demonstration on 1989-1994 data. It is not clinically validated and must never be used to make or limit treatment decisions.
