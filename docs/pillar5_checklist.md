# Pillar 5 checklist (summarised from the course page)
Due Jan 1 (extended from Dec 20, 4:29 pm; confirm the cut-off time). One attempt. 100 points. Upload .pdf/.doc/.ppt/.pptx plus coding files, named Your_Name_Assignment name.

## Step 1: Problem framing (10)
- [x] Problem statement, task type, technical metrics, business KPIs
## Step 2: Data (10)
- [x] Cited source, feature types, missing values, outliers, distributions
- [x] Data dictionary (variables, types, units, allowed values)
## Step 3: Preprocessing, EDA, features (10)
- [x] Nulls, duplicates, outliers; scaling, encoding, domain features
- [x] EDA visuals and correlations
- [x] Feature selection, PCA (t-SNE/UMAP if needed)
## Step 4: Models (20)
- [x] Multiple tuned models, metric comparison, saved models/configs
## Step 5: Ethics and bias (20)
- [x] SHAP/LIME/PDP/ICE; imbalance, leakage, overfitting
- [x] Fairness metrics across sensitive groups; mitigations
## Step 6: Presentations (10)
- [x] Technical deck, 12 slides (10 core + Step 8 and Step 9 slides)
- [x] Business deck, 8-12 slides (ROI, risks, strategy)
## Step 7: GitHub (15)
- [x] Public repo pushed: https://github.com/johnpaulroquid/SUPPORT2_Mortality_Prediction: src/, notebooks/, data/, models/
- [x] README, requirements.txt, final report, reproducible code, clean commits
- [x] Folder READMEs (src, data, notebooks, reports, images); decks kept out of GitHub (submitted separately)
- [x] Google Colab notebook with APA 7 in-text citations and reference list: `colab/SUPPORT2_Capstone_Colab.ipynb` (clean) and `colab/SUPPORT2_Capstone_Colab_executed.ipynb` (run end to end on Colab, seed 42, N_ITER=30, 37 executed code cells, 0 errors; plus one commented optional cell for the Step 8 API call)
## Optional
- [x] Step 8 deployment: local FastAPI service (`app/api.py`, validated `/predict`, `/health`, `/model-info`), 14 pytest tests, Dockerfile (not built), optional MLflow tracking, CI workflow file (not active), Streamlit demo, guide `docs/DEPLOYMENT.md`, demo GIF and screenshots in docs/demo
- [x] Step 9 GenAI: n8n agent with a local Ollama model (`docs/n8n/`), tested end to end; AI-use declaration (Claude Code used to improve the model, for Steps 8 and 9 and for the demo video with an AI-generated voice; author-reviewed script; why a local model) in `docs/GENAI_USE.md`, the README and the report; demo video recorded (`SUPPORT2_Capstone_Demo.mp4`, submitted separately), script and guide in `docs/DEMO_SCRIPT.md`, `docs/DEMO_GUIDE.md`
- [ ] Bonus (+5): creative, well-presented submission
