from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
COLUMN_NAMES = [
    "y", "x", "expert_label",
    "NDAI", "SD", "CORR",
    "DF", "CF", "BF", "AF", "AN"
]

RADIANCE_FEATURES = ["AN", "AF", "BF", "CF", "DF"]
ENGINEERED_FEATURES = ["NDAI", "SD", "CORR"]
ALL_FEATURES = RADIANCE_FEATURES + ENGINEERED_FEATURES


def load_single_image(path: Path, image_id: int) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMN_NAMES)
    df["image_id"] = image_id
    return df



def load_all_images(data_dir: Path) -> pd.DataFrame:
    files = [data_dir / "image1.txt", data_dir / "image2.txt", data_dir / "image3.txt"]
    frames = []
    for i, f in enumerate(files, start=1):
        if not f.exists():
            raise FileNotFoundError(f"Missing required data file: {f}")
        frames.append(load_single_image(f, i))
    return pd.concat(frames, ignore_index=True)



def prepare_binary_data(data_dir: Path, feature_cols: List[str] | None = None) -> pd.DataFrame:
    if feature_cols is None:
        feature_cols = ALL_FEATURES

    df = load_all_images(data_dir)
    df = df[df["expert_label"].isin([-1, 1])].copy()
    df["cloud_binary"] = (df["expert_label"] == 1).astype(int)

    keep_cols = ["image_id", "cloud_binary"] + feature_cols
    return df[keep_cols].copy()



def build_logistic_pipeline(feature_cols: List[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                feature_cols,
            )
        ],
        remainder="drop",
    )

    model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)

    return Pipeline([
        ("prep", preprocessor),
        ("model", model),
    ])



def make_group_folds(df: pd.DataFrame, group_col: str = "image_id") -> List[np.ndarray]:
    """
    Manual grouped folds: each unique image_id becomes one validation fold.
    This gives K=3 folds for the three satellite images.
    """
    folds = []
    for gid in sorted(df[group_col].unique()):
        valid_idx = df.index[df[group_col] == gid].to_numpy()
        folds.append(valid_idx)
    return folds



def cv_error_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Validation error based on balanced accuracy."""
    return 1.0 - balanced_accuracy_score(y_true, y_pred)



def _fit_and_score_fold(
    df: pd.DataFrame,
    feature_cols: List[str],
    valid_idx: np.ndarray,
) -> Dict[str, float]:
    train_df = df.drop(index=valid_idx)
    valid_df = df.loc[valid_idx]

    X_train = train_df[feature_cols]
    y_train = train_df["cloud_binary"]
    X_valid = valid_df[feature_cols]
    y_valid = valid_df["cloud_binary"]

    model = build_logistic_pipeline(feature_cols)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_valid)

    err = cv_error_metric(y_valid.to_numpy(), y_pred)
    return {
        "validation_image_id": int(valid_df["image_id"].iloc[0]),
        "n_train": int(len(train_df)),
        "n_valid": int(len(valid_df)),
        "fold_error": float(err),
    }



def run_cv_sequential(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, float, float, float]:
    folds = make_group_folds(df)
    t0 = time.perf_counter()
    results = [_fit_and_score_fold(df, feature_cols, valid_idx) for valid_idx in folds]
    runtime = time.perf_counter() - t0

    results_df = pd.DataFrame(results)
    mean_err = float(results_df["fold_error"].mean())
    var_err = float(results_df["fold_error"].var(ddof=1))
    return results_df, mean_err, var_err, runtime



def run_cv_parallel(
    df: pd.DataFrame,
    feature_cols: List[str],
    max_workers: int | None = None,
) -> Tuple[pd.DataFrame, float, float, float]:
    folds = make_group_folds(df)
    if max_workers is None:
        max_workers = len(folds)

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_fit_and_score_fold, df, feature_cols, valid_idx) for valid_idx in folds]
        results = [f.result() for f in futures]
    runtime = time.perf_counter() - t0

    results_df = pd.DataFrame(results).sort_values("validation_image_id").reset_index(drop=True)
    mean_err = float(results_df["fold_error"].mean())
    var_err = float(results_df["fold_error"].var(ddof=1))
    return results_df, mean_err, var_err, runtime



def describe_setup() -> str:
    return (
        "Model f: logistic regression with median imputation + standardization, using all predictors.\n"
        "Evaluation metric m: validation error = 1 - balanced_accuracy.\n"
        "Number of folds K: 3.\n"
        "Fold splitting scheme: grouped by image_id so that each satellite image is a validation fold once."
    )
