"""Loading, target construction and the train/test split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_raw() -> pd.DataFrame:
    """Read the raw SUPPORT2 csv (first column is an unnamed row number)."""
    df = pd.read_csv(C.RAW_CSV, index_col=0)
    df.columns = [c.replace(".", "_") for c in df.columns]
    df.index.name = "row"
    return df


def make_target(df: pd.DataFrame) -> pd.Series:
    """1 if the patient died within 180 days of study entry, else 0.

    No patient is censored before day 180 (the earliest follow-up of a survivor is 344
    days), so this label is exact for every row.
    """
    y = ((df["death"] == 1) & (df["d_time"] <= C.HORIZON_DAYS)).astype(int)
    y.name = C.TARGET
    return y


def build_modelling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Candidate predictors + audit columns + benchmark + target. Leakage columns are dropped."""
    out = df.drop(columns=C.LEAKAGE_COLS + C.REDUNDANT_COLS).copy()
    out[C.BENCHMARK_COL] = df["surv6m"]
    out[C.TARGET] = make_target(df)
    return out


def split(frame: pd.DataFrame):
    """Stratified 80/20 split with a fixed seed."""
    return train_test_split(frame, test_size=C.TEST_SIZE, stratify=frame[C.TARGET],
                            random_state=C.SEED)


def xy(frame: pd.DataFrame):
    """Features (candidate predictors only) and target."""
    return frame[C.BASE_FEATURES], frame[C.TARGET]


def save_processed():
    df = load_raw()
    frame = build_modelling_frame(df)
    train, test = split(frame)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(C.PROCESSED_DIR / "train.csv")
    test.to_csv(C.PROCESSED_DIR / "test.csv")
    return train, test


def load_processed():
    train = pd.read_csv(C.PROCESSED_DIR / "train.csv", index_col="row")
    test = pd.read_csv(C.PROCESSED_DIR / "test.csv", index_col="row")
    return train, test
