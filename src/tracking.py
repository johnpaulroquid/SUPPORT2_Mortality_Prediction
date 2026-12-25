"""Optional MLflow experiment tracking for the saved models.

    python -m src.tracking             # log the existing models/metrics.csv and model_config.json (no retraining)
    python -m src.train --mlflow       # retrain, then log
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs at http://localhost:5000
"""
import json

import pandas as pd

from src import config as C

EXPERIMENT = "support2-180d-mortality"


def log_saved_models(tracking_uri: str | None = None) -> str:
    import mlflow  # imported here so the rest of the project does not need MLflow

    mlflow.set_tracking_uri(tracking_uri or f"sqlite:///{C.ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    metrics = pd.read_csv(C.MODELS_DIR / "metrics.csv")
    cfg = json.loads((C.MODELS_DIR / "model_config.json").read_text())
    run_cfg = cfg.get("_run", {})
    with mlflow.start_run(run_name="all-models") as parent:
        mlflow.log_params({k: v for k, v in run_cfg.items() if k in ("seed", "cv_folds", "n_iter", "settings_source",
                                                                    "train_rows", "test_rows", "target")})
        mlflow.log_artifact(str(C.MODELS_DIR / "metrics.csv"))
        mlflow.log_artifact(str(C.MODELS_DIR / "model_config.json"))
        for _, r in metrics.iterrows():
            with mlflow.start_run(run_name=r["model"], nested=True):
                params = cfg.get(r["model"], {}).get("best_params", {})
                mlflow.log_params({k: str(v) for k, v in params.items()})
                mlflow.log_metrics({k: float(v) for k, v in r.items() if k != "model" and pd.notna(v)})
                art = C.MODELS_DIR / f"{r['model']}.joblib"
                if art.exists():
                    mlflow.log_artifact(str(art))
        return parent.info.run_id


if __name__ == "__main__":
    print("logged run", log_saved_models())
