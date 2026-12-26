# n8n agent for the SUPPORT2 API (optional Step 9, GenAI)

Two versions of the same workflow are provided:

* `support2_agent_ollama.workflow.json`: runs a **local model through Ollama** (`qwen2.5:7b`), no account and no API key; patient text never leaves the computer. Tested (see below).
* `support2_agent.workflow.json`: uses **Anthropic Claude** (`claude-sonnet-5-5`); needs your own Anthropic API key. Imports cleanly but was not run end to end.


`support2_agent.workflow.json` is an importable n8n workflow: **Chat Trigger -> AI Agent (Anthropic Claude) with conversation memory and two HTTP tools** that call the local FastAPI service.

| Node | Role |
|---|---|
| Chat Trigger | A chat window where a clinician describes a patient |
| SUPPORT2 Agent | Extracts the day-3 fields, asks for anything missing, shows them for confirmation, calls the tool, explains the result |
| Anthropic Chat Model | The language model (`claude-sonnet-5-5`, temperature 0). Choose your own Anthropic credential in this node |
| predict_risk (HTTP tool) | `POST http://localhost:8000/predict`; the tool description lists every field, type and allowed range |
| get_model_info (HTTP tool) | `GET http://localhost:8000/model-info` for questions about the model |
| Conversation Memory | Remembers the last 12 messages of the chat |

![n8n workflow design](../demo/n8n_workflow_design.png)

![The chat answering the test patient](../demo/n8n_chat_demo.png)

## Guardrails
* The model's number is the only source of risk figures; the agent must not compute or adjust risk.
* It extracts only what the user stated, asks for missing required fields, and echoes the fields back before calling the tool.
* The API validates every field (HTTP 422 on bad input); the agent must report the error, not guess a fix.
* Every estimate carries the advisory notice. It refuses to recommend limiting treatment, to give a prognosis as fact, or to use race, income or education (the API does not accept them).

## Run it
1. Start the API: `uvicorn app.api:app --port 8000`.
2. Start n8n (`npx n8n`, or Docker). Import the workflow: Workflows -> Import from file.
3. Open **Anthropic Chat Model**, create an Anthropic credential with your API key (the key is stored in n8n, not in this file) and select it.
4. Click **Open chat** and try: *"78 year old woman, MOSF with malignancy, metastatic cancer, 3 comorbidities, coma score 44, hospital day 5, mean BP 55, heart rate 125, resp rate 32, temp 38.2."* The expected estimate is about 0.88.

If n8n runs in Docker, change the tool URLs to `http://host.docker.internal:8000/...`. Do not expose the API publicly.

## Local model (Ollama) version

```bash
brew install ollama && ollama serve &      # or the Ollama app
ollama pull qwen2.5:7b                     # 4.7 GB, tool-calling model
```

Import `support2_agent_ollama.workflow.json`, and make sure the **Ollama Chat Model** node uses an Ollama credential with base URL `http://127.0.0.1:11434` (no key). If n8n runs in Docker, use `http://host.docker.internal:11434` and `:8000`.

### What was tested
`check_local_agent.py` replays the workflow's system prompt and tool description against the real model and the real API (the n8n chat window itself needs a browser session). Results with `qwen2.5:7b`, temperature 0:

| Case | Result |
|---|---|
| Complete high-risk patient (all 11 required fields) | Correct extraction and call; reports 88.38%, matching the API directly; lists drivers and the notice |
| Complete COPD patient with creatinine 4.0 | Correct; 20.4%; creatinine shown as raising the estimate; lists the values sent |
| Complete colon-cancer patient | Called correctly, but mapped "colon cancer (not metastatic)" to `ca: no`; arguably should be `yes` |
| Incomplete ("65 year old man with sepsis, no cancer") | **Weak:** the model filled the unstated fields with 0; the API's range check rejected them (HTTP 422) and the agent reported the rejection and the values sent |

**Take-away.** A 7B local model is good enough to demonstrate the flow on complete descriptions, but it is unreliable on incomplete or ambiguous ones, and it changes behaviour with small prompt edits. The API validation and the "values sent to the model" list are the safety net. For anything beyond a demonstration use a stronger model (the Anthropic version, or a larger Ollama model such as `qwen2.5:14b`), or replace the free-form agent with a fixed extract, check-all-fields, then call pipeline.

## Troubleshooting (found while testing in n8n 2.50)
* `ECONNREFUSED ::1:11434`: `localhost` resolved to IPv6 but Ollama listens on IPv4. Use `127.0.0.1` for Ollama and the API (the workflows already do).
* `toolHttpRequest has a supplyData method but no execute method`: use Agent node version 2.2 (set in these files), not 3.x, with the HTTP tool nodes.
* "Node does not have any credentials set": select a credential in the model node (Anthropic version only).
* The chat is set to public on `127.0.0.1` only; it is not exposed outside this computer unless you expose n8n yourself.

## Status and limits
Both workflows import into n8n 2.50.20 without errors. The Ollama version was run end to end through n8n's chat endpoint (88.38% for the high-risk case). The Anthropic version has **not** been run with a live model (it needs your API key). Free-text extraction can misread a note (units, wrong field), which is why the agent lists the values it sent. Research demonstration only: not clinically validated, advisory only.
