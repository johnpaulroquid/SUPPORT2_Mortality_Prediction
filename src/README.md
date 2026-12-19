# src

Source code for the SUPPORT2 180-day mortality project.

| File | Purpose |
|---|---|
| `config.py` | Paths, random seed, column lists (predictors and the 17 excluded leakage columns) |
| `data.py` | Loads the raw file, builds the `died_180d` target, makes the 80/20 stratified split |
| `features.py` | Cleaning (zeros to missing, domain features, log transform), winsorizing, imputation, encoding |
| `models.py` | The six models and their tuning grids |
| `evaluate.py` | Metrics, bootstrap confidence intervals, calibration, top-20% precision and recall |
| `dictionary.py` | Builds the data dictionary |
| `train.py` | Tunes and saves every model: `python -m src.train` (about 2 minutes) |
