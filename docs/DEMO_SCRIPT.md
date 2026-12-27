# Demo narration (as spoken in the video)

This is the exact text read by the AI voice in `SUPPORT2_Capstone_Demo.mp4` (about 7 minutes). On screen: the Streamlit page, the FastAPI docs page, then the n8n chat, following `docs/DEMO_GUIDE.md`. The author reviewed this script before the video was produced. Spoken spellings such as "N eight N" and "C O P D" are for the voice.

## 0. Opening

Hey everyone! This is a quick demo of my SUPPORT2 capstone project. The idea is simple: can we predict whether a seriously ill patient in hospital will die within a hundred and eighty days, using only what we know by day three?

The final model is a LightGBM classifier, and it scores an AUC of point seven eight five on held-out patients. I'll show it three ways. First, a Streamlit page you can click through. Then a FastAPI service that other software can call. And finally a chat agent I built in N eight N. One quick note before we start. This is a research demo. It's not clinically validated, and it should never be used to make treatment decisions. And every patient you'll see today is made up.

## 1. Streamlit

Alright, so here's the Streamlit page. On the left, you enter what's known by day three. Age, sex, disease group, cancer status, how many other conditions the patient has, coma score, blood pressure, heart rate, breathing rate, and temperature.

I'll start with a lower risk example. He's forty eight, he has C O P D, his blood pressure is normal, and he isn't in a coma. The model puts his risk at about thirteen percent. That's well below the study average of forty seven percent.

Now let's switch to a much sicker patient. She's seventy eight, with metastatic cancer and organ failure. Her blood pressure is low, at fifty five. Her coma score is forty four, and her heart is racing. Her risk jumps to about eighty eight percent.

And the chart shows why. These are SHAP values. Bars pointing one way push the risk up, and bars pointing the other way push it down. Here, the coma score, the low blood pressure, and the metastatic cancer are doing most of the work. So it isn't a black box.

Let me tweak a couple of things live. If I bring her blood pressure up to ninety five, and set the coma score to zero, the risk drops, and the chart updates straight away. That's what a clinician would expect to see.

## 2. FastAPI

That page is for people. For other software, the same model sits behind a FastAPI service. This is its automatic documentation page.

First, a health check. It just confirms that the service is up and the model has loaded.

Next, model info. It tells you what the model is: its inputs, the test AUC, the Brier score of point one eight eight, the published SUPPORT benchmark, and a disclaimer.

Now for a prediction. I send the day three details for that same sicker patient, as JSON. And back comes the risk, about point eight eight, the study average, the top eight drivers and which way they push, plus the advisory notice.

Lab values are optional. Here I've added creatinine, oxygen levels, and albumin for a heart failure patient, and the estimate shifts. If a value is missing, it's simply treated as missing, exactly like it was in training.

Finally, the guardrail. I'm sending an age of five, and a coma score of a hundred and fifty. Neither makes sense for this model. The API answers with an H T T P four twenty two error and rejects the request before it ever reaches the model. There are fourteen automated tests covering this service.

## 3. n8n agent

The third front end is an AI agent, built in N eight N. A chat window feeds an agent. The agent uses a small language model that runs right here on my laptop through Ollama. It has some memory, and two tools that call the same FastAPI service.

I chose a local model for privacy. No case text leaves this computer, and there's no account or API key involved. And the key rule is this: the language model never makes the prediction. It only turns text into fields, and explains the result. The number always comes from the validated LightGBM model, through the API.

So let me describe a patient in plain English. A seventy eight year old woman, metastatic cancer, coma score forty four, blood pressure fifty five, and so on. The local model takes a little while to answer, so bear with it.

And there it is. The agent pulled out the fields, called the API, and answered with about eighty eight percent. That matches the API result exactly. It lists the main drivers, tells me which optional fields the model didn't have, and ends with the advisory notice.

Because the agent has memory, I can ask a follow up. What if her blood pressure was ninety five, and her coma score was zero?

It calls the API again, and the risk falls to about sixty five percent.

Okay, now here's an honest limitation. Let me give it an incomplete description. A sixty five year old man with sepsis, and no cancer. That's all.

It still gave me an answer, about thirty two percent, even though I never mentioned blood pressure, heart rate, breathing rate, or temperature. The small model filled those required fields with its own assumed values, and the reply doesn't show them. That's a real weakness. The API catches impossible values, but not plausible guesses. For real use, I'd want a larger model, or a fixed pipeline that refuses to score when required fields are missing.

## 4. Close

So, to wrap up. One validated model, and three ways to use it. A Streamlit page for people, a FastAPI service with input checks and tests for software, and a local N eight N agent for plain language. All the code, the instructions, and the A I use declaration are in my GitHub repository. I used Claude Code as a coding assistant, and the declaration explains how. Thanks for watching!

