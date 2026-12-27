# Generative AI use statement (Step 9)

## 1. AI coding tools used for development
An AI coding assistant, **Claude Code (Anthropic)**, was used to assist with this project. It was used to **improve the model**, for the **deployment of the model (Step 8)** and the **GenAI agent (Step 9)**, and to produce the **demo video and its voice-over**:

* **Step 8, deployment:** writing and testing the FastAPI service (`app/api.py`, `src/serving.py`, `tests/`), the Streamlit demo, the Dockerfile and the MLflow logging.
* **GitHub:** the AI coding tool committed and pushed the project files to this GitHub repository (the commits are made under the author's own account; the author decides what is published).
* **Step 9, GenAI agent:** building and testing the n8n agent workflow and its local Ollama model setup (`docs/n8n/`).
* **Demo video:** the AI coding tool wrote the demo guide (`docs/DEMO_GUIDE.md`) and the narration script (`docs/DEMO_SCRIPT.md`), and automated the screen capture of the three demos (Streamlit, FastAPI, n8n) with a scripted browser that records page content only. **The narration is an AI-generated voice** (an open-source neural text-to-speech voice, Kokoro, a blend of its "Liam" and "Puck" voices, run locally on the author's computer; the model files were downloaded from the public `thewh1teagle/kokoro-onnx` GitHub releases), not the author's own voice.
* **Improving the model:** drafting and debugging the pipeline in `src/`, designing the cross-validated random-search tuning, the leakage experiments, the calibration, SHAP/LIME/PDP and fairness analyses, and the checks that the saved models reproduce the reported metrics.

**Human review.** The author chose the dataset and the problem, directed every step, and reviewed the results. **The narration script was evaluated by the author before the deployment was finalised and before the demo video was produced.** The author is responsible for the code, the numbers, the video content and the conclusions. The AI tool was an assistant, not an author of record.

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

### Guardrails built into the agent
* Risk figures come only from the API response; the agent must not compute or adjust risk.
* It extracts only values the user stated and asks for the missing required fields; optional fields are never demanded.
* The API validates every field against clinical ranges (HTTP 422), so an impossible value is rejected; the agent is instructed to list the **exact values sent**, although in testing it did not always do so.
* Every estimate carries the notice "Research demonstration only. Not clinically validated (data from 1989-1994). Advisory only: never use this to make or limit treatment decisions."
* It refuses to recommend limiting treatment, to state a prognosis as fact, or to use race, income or education (the API does not accept them).

### Test results and known weaknesses
`docs/n8n/check_local_agent.py` and a call to the running n8n chat endpoint were used to test the local agent:

* Complete case descriptions: the fields were extracted correctly and the risk matched the API (high-risk example 88.4%).
* Incomplete descriptions: the 7B model fills missing required fields with its own assumed values. Sometimes the API's range check rejects them and the agent reports it; in the demo-video test it instead returned an estimate (about 32%) without showing the assumed values. The API catches impossible values, not plausible guesses. Changing the prompt fixed one failure and caused another, so the prompt was frozen at the best version.
* One ambiguous phrase ("colon cancer, not metastatic") was mapped to `ca: no`, which is arguable.

So the agent is adequate for a demonstration on complete descriptions. For anything beyond that it would need a stronger model, or a fixed extract, check-all-fields, then call pipeline instead of a free-form agent, plus clinical review.

## 3. Checks and limits
* AI-generated code and text can be wrong, so results were verified against saved outputs (`notebooks/`, `models/metrics.csv`); 14 automated tests check the API and that the saved model reproduces the held-out ROC-AUC (0.785).
* Leakage and fairness claims were tested with experiments, not asserted.
* References were checked against the publishers' records (DOI registry and proceedings pages).
* No patient-level or personal data was sent to any outside service. The dataset is a public research dataset; the local language model runs offline once downloaded; the author's name and e-mail are not in any prompt or file sent out.
* The model is a research demonstration on 1989-1994 data. It is not clinically validated and must never be used to make or limit treatment decisions.
