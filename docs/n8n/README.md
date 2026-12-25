# n8n agent for the SUPPORT2 API (optional Step 9, GenAI)

`support2_agent.workflow.json` is an importable n8n workflow: **Chat Trigger -> AI Agent (Anthropic Claude) with conversation memory and two HTTP tools** that call the local FastAPI service.

| Node | Role |
|---|---|
| Chat Trigger | A chat window where a clinician describes a patient |
| SUPPORT2 Agent | Extracts the day-3 fields, asks for anything missing, shows them for confirmation, calls the tool, explains the result |
| Anthropic Chat Model | The language model (`claude-sonnet-5-5`, temperature 0). Choose your own Anthropic credential in this node |
| predict_risk (HTTP tool) | `POST http://localhost:8000/predict`; the tool description lists every field, type and allowed range |
| get_model_info (HTTP tool) | `GET http://localhost:8000/model-info` for questions about the model |
| Conversation Memory | Remembers the last 12 messages of the chat |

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

## Status and limits
The workflow imports into n8n 2.50.20 without errors. It has **not** been run end to end with a live model, because that needs your API key. Free-text extraction can misread a note (units, wrong field), which is why the agent confirms the fields first. Research demonstration only: not clinically validated, advisory only.
