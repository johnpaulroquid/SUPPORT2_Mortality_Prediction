"""Model zoo and hyper-parameter search spaces."""
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config as C
from .features import build_preprocessor


def model_zoo(normal_fill: bool = False):
    """name -> (pipeline, param_distributions). Parameter names use the `clf__` prefix."""
    def pipe(clf):
        return Pipeline([("pre", build_preprocessor(normal_fill)), ("clf", clf)])

    zoo = {
        "baseline_prior": (pipe(DummyClassifier(strategy="prior")), {}),
        "logistic_regression": (
            pipe(LogisticRegression(max_iter=3000, random_state=C.SEED)),
            {"clf__C": loguniform(1e-3, 1e2), "clf__class_weight": [None, "balanced"]},
        ),
        "random_forest": (
            pipe(RandomForestClassifier(n_jobs=1, random_state=C.SEED)),
            {"clf__n_estimators": randint(200, 600), "clf__max_depth": [None, 6, 8, 12, 16],
             "clf__min_samples_leaf": randint(2, 30), "clf__max_features": ["sqrt", "log2", 0.3, 0.5]},
        ),
        "xgboost": (
            pipe(XGBClassifier(tree_method="hist", n_jobs=1, random_state=C.SEED,
                               eval_metric="logloss")),
            {"clf__n_estimators": randint(150, 700), "clf__learning_rate": loguniform(0.01, 0.2),
             "clf__max_depth": randint(2, 7), "clf__min_child_weight": randint(1, 20),
             "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
             "clf__reg_lambda": loguniform(0.1, 30)},
        ),
        "lightgbm": (
            pipe(LGBMClassifier(n_jobs=1, random_state=C.SEED, verbose=-1)),
            {"clf__n_estimators": randint(150, 700), "clf__learning_rate": loguniform(0.01, 0.2),
             "clf__num_leaves": randint(4, 48), "clf__min_child_samples": randint(10, 80),
             "clf__subsample": uniform(0.6, 0.4), "clf__subsample_freq": [1],
             "clf__colsample_bytree": uniform(0.5, 0.5), "clf__reg_lambda": loguniform(0.1, 30)},
        ),
        "mlp": (
            pipe(MLPClassifier(max_iter=600, early_stopping=True, random_state=C.SEED)),
            {"clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
             "clf__alpha": loguniform(1e-5, 1e-1), "clf__learning_rate_init": loguniform(5e-4, 1e-2)},
        ),
    }
    return zoo
