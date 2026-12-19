"""Cleaning, domain features and the preprocessing pipeline.

Everything that learns from data (clipping limits, medians, scaling, one-hot levels) is
fitted inside the sklearn pipeline, so it only ever sees the training fold.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

ZERO_AS_MISSING = ["meanbp", "hrt", "resp", "wblc", "glucose"]   # a value of 0 is not physiological
LOG_COLS = ["wblc", "bili", "crea", "bun", "glucose", "urine", "hday"]  # right-skewed

ENGINEERED_CONTINUOUS = ["shock_index", "bun_crea_ratio", "n_abnormal"]
FLAG_COLS = ["hypotension", "tachycardia", "tachypnea", "low_pafi", "acidosis",
             "hyponatremia", "hypoalbuminemia", "hyperbilirubinemia"]


class ClinicalCleaner(BaseEstimator, TransformerMixin):
    """Stateless cleaning and domain features.

    normal_fill=True replaces missing baseline labs with the normal values recommended in
    the SUPPORT documentation and keeps a `<col>_was_missing` flag for each of them.
    """

    def __init__(self, normal_fill: bool = False):
        self.normal_fill = normal_fill

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in ZERO_AS_MISSING:
            X.loc[X[c] == 0, c] = np.nan
        if self.normal_fill:
            for c, v in C.NORMAL_FILL.items():
                X[f"{c}_was_missing"] = X[c].isna().astype(int)
                X[c] = X[c].fillna(v)
        # domain features on the original clinical scale
        X["shock_index"] = X["hrt"] / X["meanbp"]
        X["bun_crea_ratio"] = X["bun"] / X["crea"]
        X["hypotension"] = (X["meanbp"] < 60).astype(int)
        X["tachycardia"] = (X["hrt"] > 120).astype(int)
        X["tachypnea"] = (X["resp"] > 30).astype(int)
        X["low_pafi"] = (X["pafi"] < 200).astype(int)
        X["acidosis"] = (X["ph"] < 7.30).astype(int)
        X["hyponatremia"] = (X["sod"] < 130).astype(int)
        X["hypoalbuminemia"] = (X["alb"] < 2.5).astype(int)
        X["hyperbilirubinemia"] = (X["bili"] > 2.0).astype(int)
        X["n_abnormal"] = X[FLAG_COLS].sum(axis=1)
        for c in LOG_COLS:
            X[c] = np.log1p(X[c])
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to the [lower, upper] quantiles learned on the training data."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        if hasattr(X, "columns"):                  # remember column names for pandas output
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.asarray(input_features, dtype=object)


def continuous_columns(normal_fill: bool = False):
    return C.CONTINUOUS_BASE + ENGINEERED_CONTINUOUS


def binary_columns(normal_fill: bool = False):
    cols = C.BINARY_BASE + FLAG_COLS
    if normal_fill:
        cols = cols + [f"{c}_was_missing" for c in C.NORMAL_FILL]
    return cols


def build_preprocessor(normal_fill: bool = False, winsor=(0.005, 0.995)) -> Pipeline:
    num = Pipeline([
        ("winsor", Winsorizer(*winsor)),
        ("impute", SimpleImputer(strategy="median", add_indicator=not normal_fill)),
        ("scale", StandardScaler()),
    ])
    prep = ColumnTransformer(
        [("num", num, continuous_columns(normal_fill)),
         ("bin", "passthrough", binary_columns(normal_fill)),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), C.CATEGORICAL)],
        verbose_feature_names_out=False,
    )
    prep.set_output(transform="pandas")   # keep column names for LightGBM / importance plots
    return Pipeline([("clean", ClinicalCleaner(normal_fill=normal_fill)), ("prep", prep)])


def feature_names(fitted_preprocessor: Pipeline):
    return list(fitted_preprocessor.named_steps["prep"].get_feature_names_out())


class DropCols(BaseEstimator, TransformerMixin):
    """Drop named columns from a DataFrame (used for ablation experiments)."""

    def __init__(self, cols=()):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.cols if c in X.columns])


def engineered_output_columns(names):
    """Names (in a preprocessed frame) created by feature engineering rather than raw measurement."""
    return [n for n in names if n in ENGINEERED_CONTINUOUS or n in FLAG_COLS]


def indicator_output_columns(names):
    return [n for n in names if n.startswith("missingindicator_") or n.endswith("_was_missing")]
