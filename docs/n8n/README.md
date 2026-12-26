# n8n agent for the SUPPORT2 API (optional Step 9, GenAI)

`support2_agent_ollama.workflow.json` is an importable n8n workflow: **Chat Trigger -> AI Agent (local Ollama model `qwen2.5:7b`) with conversation memory and two HTTP tools** that call the local FastAPI service. It needs no account and no API key, and patient text never leaves the computer.

![n8n workflow design](../demo/n8n_workflow_design.png)

![The chat answering the test patient](../demo/n8n_chat_demo.png)

## How the agentic flow works
An agent is a language model that can decide to use tools and then read their results. Here:

1. **Chat.** A clinician describes a case in plain language in the chat window (Chat Trigger).
2. **Reason.** The agent (the local `qwen2.5:7b` model, with the last 12 messages as memory) reads the text and extracts the day-3 fields. If a required field is missing it asks for it instead of guessing.
3. **Act.** With all required fields it calls the `predict_risk` tool, an HTTP `POST /predict` to the FastAPI service. The API validates every value (HTTP 422 if out of range), scores the case with the LightGBM model and returns the risk, the study average, the top SHAP drivers and the advisory notice. The `get_model_info` tool answers questions about the model.
4. **Observe and answer.** The agent reads the tool result and explains it in plain language. The numbers come only from the API; the language model never predicts.

The agent can repeat steps 2 to 4 (for example after the user corrects a value). The prediction itself is always the validated LightGBM model, so the language model adds an interface, not a new claim.

| Node | Role |
|---|---|
| Chat Trigger | A chat window where a clinician describes a patient |
| SUPPORT2 Agent | Extracts the day-3 fields, asks for anything missing, calls the tool, explains the result |
| Ollama Chat Model | The local language model (`qwen2.5:7b`, temperature 0) |
| predict_risk (HTTP tool) | `POST http://127.0.0.1:8000/predict`; the tool description lists every field, type and allowed range |
| get_model_info (HTTP tool) | `GET http://127.0.0.1:8000/model-info` for questions about the model |
| Conversation Memory | Remembers the last 12 messages of the chat |

## Why a local Ollama model
Privacy (case text stays on the computer), no account, key or cost, a small task that suits a small open model (it extracts fields and phrases an explanation), and repeatable behaviour at temperature 0. The price is capability, as the tests below show.

## Guardrails
* The model's number is the only source of risk figures; the agent must not compute or adjust risk.
* It extracts only what the user stated and asks for missing required fields; optional fields are never demanded.
* The API validates every field (HTTP 422 on bad input); the agent must report the error, not guess a fix, and lists the values it sent.
* Every estimate carries the advisory notice. It refuses to recommend limiting treatment, to give a prognosis as fact, or to use race, income or education (the API does not accept them).

## Run it
```bash
uvicorn app.api:app --port 8000            # 1. the API (repo root)
brew install ollama && ollama serve &      # 2. Ollama (or the Ollama app)
ollama pull qwen2.5:7b                     #    4.7 GB, tool-calling model, once
npx n8n                                    # 3. n8n (or Docker)
```
4. In n8n: Workflows -> Import from file -> `support2_agent_ollama.workflow.json`.
5. Open the **Ollama Chat Model** node and make sure it uses an Ollama credential with base URL `http://127.0.0.1:11434` (no key). Publish the workflow, then click **Open chat**.
6. Try: *"78 year old woman, MOSF with malignancy, metastatic cancer, 3 comorbidities, coma score 44, hospital day 5, mean BP 55, heart rate 125, resp rate 32, temp 38.2."* The expected estimate is about 88%.

If n8n runs in Docker, use `http://host.docker.internal:8000/...` and `:11434`. Do not expose the API or the chat publicly: the chat has no login.

## What was tested
The workflow was run end to end through n8n's chat endpoint (88.38% for the high-risk case, as in the screenshot). `check_local_agent.py` also replays the workflow's system prompt and tool description against the real model and the real API for more cases. Results with `qwen2.5:7b`, temperature 0:

| Case | Result |
|---|---|
| Complete high-risk patient (all 11 required fields) | Correct extraction and call; reports 88.38%, matching the API directly; lists drivers and the notice |
| Complete COPD patient with creatinine 4.0 | Correct; 20.4%; creatinine shown as raising the estimate; lists the values sent |
| Complete colon-cancer patient | Called correctly, but mapped "colon cancer (not metastatic)" to `ca: no`; arguably should be `yes` |
| Incomplete ("65 year old man with sepsis, no cancer") | **Weak:** the model filled the unstated fields with 0; the API's range check rejected them (HTTP 422) and the agent reported the rejection and the values sent |

**Take-away.** A 7B local model is good enough to demonstrate the flow on complete descriptions, but it is unreliable on incomplete or ambiguous ones, and it changes behaviour with small prompt edits. The API validation and the "values sent to the model" list are the safety net. For anything beyond a demonstration use a larger model (for example `qwen2.5:14b`), or replace the free-form agent with a fixed extract, check-all-fields, then call pipeline.

## Troubleshooting (found while testing in n8n 2.50)
* `ECONNREFUSED ::1:11434`: `localhost` resolved to IPv6 but Ollama listens on IPv4. Use `127.0.0.1` for Ollama and the API (the workflow already does).
* `toolHttpRequest has a supplyData method but no execute method`: use Agent node version 2.2 (set in this file), not 3.x, with the HTTP tool nodes.
* The chat is public on `127.0.0.1` only; it is not exposed outside this computer unless you expose n8n yourself.

## Status and limits
The workflow imports into n8n 2.50.20 without errors and was run end to end with the local model. Free-text extraction can misread a note (units, wrong field), which is why the agent lists the values it sent. Research demonstration only: not clinically validated, advisory only.
