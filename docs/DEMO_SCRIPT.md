# Demo recording script (about 6 to 7 minutes)

Read-aloud script for the screen recording. **Bold lines in [brackets]** are actions; plain text is what you say. Pace: about 130 words a minute. Ask your instructor if a time limit applies. Patient values are in `docs/DEMO_GUIDE.md`.

Setup before recording: API, Streamlit, Ollama and n8n running; one warm-up chat message sent; browser tabs open in this order: Streamlit (8501), API docs (8000/docs), n8n (5678). Close other windows and notifications.

---

## 0. Opening (about 30 s)

[Show the Streamlit tab.]

Hello, I'm [your name]. This is the demo for my SUPPORT2 capstone. The model predicts whether a seriously ill hospitalised patient will die within 180 days, using only information available by study day 3.

The final model is a LightGBM classifier with a test AUC of 0.785. Today I'll show it three ways: a point-and-click Streamlit page, a FastAPI service for other software, and an n8n chat agent that works from plain text.

One important note first: this is a research demonstration. It is not clinically validated and must never be used to make treatment decisions. All patients you will see are invented.

## 1. Streamlit (about 2 min)

[Streamlit tab. Sidebar: Start from an example -> Lower-risk example.]

This is the Streamlit page. On the left, a clinician enters the day-3 information: age, sex, disease group, cancer status, comorbidities, coma score, blood pressure, heart rate, breathing rate and temperature.

I've loaded a lower-risk example: a 48-year-old man with COPD, normal blood pressure, and no coma. The estimated 180-day risk is about 13 percent, well below the study average of 47 percent.

[Switch to Higher-risk example.]

Now a higher-risk patient: a 78-year-old woman with metastatic cancer and organ failure, a low blood pressure of 55, a coma score of 44 and a fast heart rate. The risk jumps to about 88 percent.

[Point at the SHAP chart.]

The bar chart explains why. These are SHAP values. Red bars push the risk up, blue bars push it down. Here, the coma score, the low blood pressure and the metastatic cancer are the main drivers, so the model is not a black box.

[Drag Mean blood pressure from 55 to 95, then Coma score from 44 to 0.]

Let me change two things live. If I raise her blood pressure to 95 and set the coma score to zero, the risk falls sharply and the bars update. This shows the page responds the way a clinician would expect.

## 2. FastAPI (about 2 min)

[Switch to the 8000/docs tab.]

Streamlit is for people. For other software, the same model is served through a FastAPI service. This is its automatic documentation page.

[Open GET /health, Try it out, Execute.]

The health check confirms the service is up and the model loads.

[Open GET /model-info, Execute.]

Model-info reports what the model is: the inputs, the test AUC of 0.785, the Brier score of 0.188, the published SUPPORT benchmark of 0.79, and the disclaimer.

[Open POST /predict, Try it out, paste patient C, Execute.]

Now a prediction. I send the day-3 fields for the same higher-risk patient as JSON. The response gives the risk, about 0.88, the study average of 0.468, the top eight drivers with their direction, and the advisory notice.

[Add "crea": 4.0, "pafi": 150, "alb": 2.2 to patient E, Execute.]

Lab values are optional. Here I add creatinine, oxygenation and albumin to a heart-failure patient, and the estimate changes. If a value is missing, it is treated as missing, exactly as in training.

[Paste the bad request: age 5, coma score 150, Execute.]

Finally, the guardrail. I send an age of 5 and a coma score of 150, which are impossible for this model. The API returns HTTP 422 and rejects the request before it reaches the model. Bad input can never produce a silent, misleading prediction. The service is covered by 14 automated tests.

## 3. n8n agent (about 2 min)

[Switch to the n8n tab and show the workflow canvas.]

The third front end is an AI agent built in n8n. Here is the design. A chat window feeds an AI agent, which uses a local language model, Qwen 2.5 seven-billion, running on my own computer through Ollama. It has memory and two tools that call the same FastAPI service.

I chose a local model for privacy: no case text leaves the computer, and no account or API key is needed.

The key design rule: the language model never predicts. It only turns text into fields and explains the result. The number always comes from the validated LightGBM model through the API.

[Click Open chat, paste the patient C description, send.]

I'll describe the patient in plain English: a 78-year-old woman with metastatic cancer, a coma score of 44, a blood pressure of 55, and so on.

[Wait for the reply.]

The agent extracts the fields, calls the API, and answers: about 88 percent, matching the API result exactly. It lists the values it sent, so I can check them, gives the main drivers, and ends with the advisory notice.

[Type: What if her mean blood pressure was 95 and coma score 0?]

Because the agent has memory, I can ask a follow-up. It calls the API again and the risk falls.

[Type: 65 year old man with sepsis, no cancer.]

Now an honest limitation. I give it an incomplete description. The small seven-billion model sometimes fills the gaps with made-up values. The API's range check rejects them, and the agent reports the rejection. That is exactly why the validation layer exists. For real use, I would use a larger model or a fixed extract-validate-call pipeline.

## 4. Close (about 30 s)

[Return to the Streamlit tab or the GitHub repo.]

To summarise: one validated model, three ways to use it. A Streamlit page for people, a FastAPI service with input validation and tests for software, and a local n8n agent for plain-language use.

All the code, the instructions and the AI-use declaration are in my GitHub repository. Claude Code was used as a coding assistant, and the declaration describes how.

Thank you for watching.

---

## Tips for recording
* Do one dry run; the first n8n reply is slow if the model is cold, so edit out waiting time or send the warm-up message beforehand.
* Zoom the browser to 125 percent so text is readable.
* If n8n or Ollama misbehaves during recording, pause and fix it; do not improvise around it. Backups: `docs/demo/api_demo.gif`, `n8n_chat_demo.png`, `n8n_workflow_design.png`.
* Do not show the Colab scratch tab, your email, or other browser tabs.
