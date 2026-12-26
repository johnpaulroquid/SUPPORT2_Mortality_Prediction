# Live demo guide: Streamlit, FastAPI and n8n

Research demonstration only. Not clinically validated, advisory only. Allow about 6 minutes: 2 per part.
Dummy patients are invented; none is a real person. Risk values below were produced by the saved model.

## 0. Start everything (3 terminals, repo root)

```bash
# Terminal 1: API (needed by FastAPI demo AND n8n)
uvicorn app.api:app --port 8000
# Terminal 2: Streamlit
streamlit run app/app.py            # opens http://localhost:8501
# Terminal 3: n8n (Ollama must also be running: open the Ollama app or `ollama serve`)
npx n8n                             # http://localhost:5678
```

Pre-flight (30 s before presenting): `curl localhost:8000/health` returns `{"status":"ok"}`; `curl localhost:11434` says "Ollama is running"; n8n opens and the workflow is published. Do one throwaway chat message first so the local model is warm (the first reply can take about a minute).

## Dummy patients

| ID | Profile | Expected 180-day risk |
|---|---|---|
| A Lower | 48 M, COPD, no cancer, 0 comorbidities, coma 0, hospital day 1, BP 95, HR 82, RR 20, temp 36.8 | about 13% |
| B Moderate | 65 M, ARF/MOSF w/Sepsis, no cancer, 1 comorbidity, coma 0, day 1, BP 80, HR 100, RR 24, temp 37.0 | about 24% |
| C Higher | 78 F, MOSF w/Malig, metastatic, 3 comorbidities, coma 44, day 5, BP 55, HR 125, RR 32, temp 38.2 | about 88% |
| D Lung cancer | 70 M, Lung Cancer, metastatic, 2 comorbidities, coma 0, day 3, BP 70, HR 110, RR 28, temp 37.5 | about 75% |
| E CHF | 72 F, CHF, no cancer, 2 comorbidities, coma 0, day 2, BP 85, HR 95, RR 22, temp 36.9 | about 23% |

## 1. Streamlit (point-and-click)

1. Open http://localhost:8501. Say: "A clinician enters day-3 information and gets a risk estimate with reasons."
2. Sidebar, **Start from an example** -> *Lower-risk example* (patient A): about 13%. Then *Higher-risk example* (patient C): about 88%.
3. Change one slider live: with C loaded, drag **Mean blood pressure** up from 55 to 95 and **Coma score** from 44 to 0. The risk drops. Point at the SHAP bar chart: red bars push risk up, blue push it down.
4. Close: "Same model file and scoring code as the API; the page is just a front end."

## 2. FastAPI (for other software)

1. Open http://localhost:8000/docs (interactive Swagger page).
2. **GET /health** -> Try it out -> Execute -> `{"status":"ok"}`.
3. **GET /model-info** -> Execute: shows test AUC 0.785, Brier 0.188, the benchmark and the disclaimer.
4. **POST /predict** -> Try it out, paste patient C:

```json
{"age": 78, "sex": "female", "dzgroup": "MOSF w/Malig", "ca": "metastatic", "num_co": 3,
 "scoma": 44, "hday": 5, "meanbp": 55, "hrt": 125, "resp": 32, "temp": 38.2}
```
   Response: `risk_180d` about 0.88, study average 0.468, the top eight SHAP drivers, and the advisory notice.
5. Add optional labs to show they change the estimate: add `"crea": 4.0, "pafi": 150, "alb": 2.2` to patient E (CHF) and compare with E without them.
6. **Guardrail (say this out loud):** send bad input, e.g. `{"age": 5, "sex": "male", "dzgroup": "COPD", "ca": "no", "num_co": 0, "scoma": 150, "hday": 1, "meanbp": 95, "hrt": 82, "resp": 20, "temp": 36.8}` -> HTTP 422, rejected before reaching the model. A backup recording is `docs/demo/api_demo.gif`.

Terminal alternative: the `curl` example in `docs/DEPLOYMENT.md`.

## 3. n8n agent (free text in, validated model out)

1. Open http://localhost:5678, open the workflow **SUPPORT2 Agent** and show the canvas: Chat Trigger -> AI Agent (Ollama `qwen2.5:7b`, memory, two HTTP tools). Explain: "The language model only turns text into fields and explains the result. The number always comes from the API."
2. Click **Open chat** and paste patient C (complete description, the reliable path):

   > 78 year old woman, MOSF with malignancy, metastatic cancer, 3 comorbidities, coma score 44, hospital day 5, mean BP 55, heart rate 125, resp rate 32, temp 38.2.

   Expected: about 88%, the values it sent, the drivers, and the advisory notice.
3. Second message (memory): *"What if her mean blood pressure was 95 and coma score 0?"* The agent re-calls the API; risk falls.
4. Another complete patient (E): *"72 year old woman with CHF, no cancer, 2 comorbidities, coma score 0, hospital day 2, mean BP 85, heart rate 95, respiratory rate 22, temperature 36.9."* Expected about 23%.
5. Show the guardrail honestly: *"65 year old man with sepsis, no cancer."* The 7B model may fill the gaps with its own assumed values. In the latest test it returned about 32% without showing them; sometimes the API rejects them (422) instead. Say: "The API catches impossible values, not plausible guesses; a larger model or a fixed pipeline that refuses to score is the next step."

## If something fails
* n8n chat stuck: Ollama not running (`ollama serve`) or first-call warm-up; wait, or retry.
* n8n tool error: API not running on port 8000. Use `127.0.0.1`, not `localhost`.
* Anything broken on the day: show `docs/demo/api_demo.gif`, `docs/demo/n8n_chat_demo.png`, `docs/demo/n8n_workflow_design.png` and the Streamlit screenshots in `docs/demo/`.
