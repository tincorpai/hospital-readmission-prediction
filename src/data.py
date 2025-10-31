
"""
data.py
--------

Data loading & preprocessing utilities for the Hospital Readmission Prediction project.

This module cleans and preprocesses the uploaded dataset:
  - diabetic_data.csv
  - IDS_mapping.csv (optional)

Core features:
- Cleans missing tokens ("?"), numeric conversion, and ICD-9 bucketing.
- Creates binary target (<30 → 1, NO/>30 → 0).
- Prepares sklearn pipelines for imputation + encoding.
- Performs stratified train/val/test splits.
- Optional SMOTE to address class imbalance.

Usage:
    from data import load_dataset_splits

    X_train, y_train, X_val, y_val, X_test, y_test, preprocess = load_dataset_splits(
        data_csv="diabetic_data.csv",
        ids_mapping_csv="IDS_mapping.csv",
        target="readmitted",
        make_binary=True,
        smote=True,
        random_state=42
    )
"""

from __future__ import annotations
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, List
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


# ------------------------- Defaults -------------------------- #
DEFAULT_DATA_CSV = "data/raw/diabetic_data.csv"
DEFAULT_IDS_MAP = "data/raw/IDS_mapping.csv"
RANDOM_STATE = 42


# ------------------------- Helper Functions -------------------------- #
def _coerce_na(df: pd.DataFrame) -> pd.DataFrame:
    """Replace common missing tokens with NaN and strip strings."""
    df = df.copy()
    df.replace("?", np.nan, inplace=True)
    for col in df.select_dtypes(include="object"):
        df[col] = df[col].astype(str).str.strip()
    return df


def _age_to_midpoint(age_str: str) -> float:
    """Convert age range like '[70-80)' to numeric midpoint (e.g., 75)."""
    if not isinstance(age_str, str) or "-" not in age_str:
        return np.nan
    clean = age_str.replace("[", "").replace("(", "").replace(")", "").replace("]", "")
    try:
        lo, hi = clean.split("-")
        return (float(lo) + float(hi)) / 2.0
    except Exception:
        return np.nan


def _map_ordered_feature(series: pd.Series, order: List[str]) -> pd.Series:
    mapping = {v: i for i, v in enumerate(order)}
    return series.map(mapping)


def _bucket_icd9(code: str) -> str:
    """Simplified ICD-9 bucketing."""
    if pd.isna(code) or not isinstance(code, str):
        return "missing"
    code = code.strip()
    if code.startswith(("V", "v")):
        return "V_codes"
    if code.startswith(("E", "e")):
        return "E_codes"
    digits = ''.join(ch for ch in code if ch.isdigit())
    if len(digits) < 3:
        return "other"
    k = int(digits[:3])
    if 1 <= k <= 139:
        return "infectious"
    if 140 <= k <= 239:
        return "neoplasms"
    if 240 <= k <= 279:
        return "endocrine_nutritional_metabolic"
    if 390 <= k <= 459:
        return "circulatory"
    if 460 <= k <= 519:
        return "respiratory"
    if 520 <= k <= 579:
        return "digestive"
    if 580 <= k <= 629:
        return "genitourinary"
    if 680 <= k <= 709:
        return "skin_subcutaneous"
    if 710 <= k <= 739:
        return "musculoskeletal"
    if 780 <= k <= 799:
        return "symptoms_signs_ill_defined"
    if 800 <= k <= 999:
        return "injury_poisoning"
    return "other"


def _prepare_target(df: pd.DataFrame, target: str = "readmitted", make_binary: bool = True) -> pd.Series:
    """Prepare target column. If make_binary, '<30' -> 1; others -> 0."""
    y = df[target].copy()
    if make_binary:
        y = (y == "<30").astype(int)
    return y


def _safe_read_csv(path: Optional[str | Path]) -> Optional[pd.DataFrame]:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        warnings.warn(f"Mapping file not found at {p}. Skipping.")
        return None
    return pd.read_csv(p)


# --------------------------- Public API -------------------------------- #
def load_raw_dataframe(
    data_csv: str | Path = DEFAULT_DATA_CSV,
    ids_mapping_csv: Optional[str | Path] = DEFAULT_IDS_MAP,
) -> pd.DataFrame:
    """Load the raw dataset and optionally merge/enrich using IDS mapping."""
    df = pd.read_csv(data_csv)
    df = _coerce_na(df)
    df = df.drop_duplicates()

    if "gender" in df.columns:
        df["gender"] = df["gender"].replace({"Unknown/Invalid": np.nan})
    if "age" in df.columns:
        df["age_num"] = df["age"].apply(_age_to_midpoint)
    if "max_glu_serum" in df.columns:
        df["max_glu_serum_ord"] = _map_ordered_feature(df["max_glu_serum"], ["None", "Norm", ">200", ">300"])
    if "A1Cresult" in df.columns:
        df["A1Cresult_ord"] = _map_ordered_feature(df["A1Cresult"], ["None", "Norm", ">7", ">8"])

    for dcol in ["diag_1", "diag_2", "diag_3"]:
        if dcol in df.columns:
            df[f"{dcol}_bucket"] = df[dcol].apply(_bucket_icd9)

    ids_map = _safe_read_csv(ids_mapping_csv)
    if ids_map is not None and {"code", "description"}.issubset(ids_map.columns):
        for dcol in ["diag_1", "diag_2", "diag_3"]:
            if dcol in df.columns:
                df = df.merge(
                    ids_map.rename(columns={"code": dcol, "description": f"{dcol}_desc"}),
                    on=dcol, how="left",
                )
    return df


@dataclass
class PreprocessArtifacts:
    pipeline: Pipeline
    feature_names: List[str]
    target_name: str


def build_preprocess_pipeline(df: pd.DataFrame, target: str = "readmitted") -> PreprocessArtifacts:
    """Build sklearn ColumnTransformer pipeline."""
    df = df.copy()
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    cat_cols = list(df.select_dtypes(include=["object", "category"]).columns)
    if target in numeric_cols:
        numeric_cols.remove(target)
    if target in cat_cols:
        cat_cols.remove(target)

    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    pre = ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, cat_cols)
    ], remainder="drop", verbose_feature_names_out=False)

    pre_fitted = pre.fit(df.drop(columns=[target], errors="ignore"))
    feature_names = list(pre_fitted.get_feature_names_out())
    return PreprocessArtifacts(pipeline=pre, feature_names=feature_names, target_name=target)


def split_data(df: pd.DataFrame, target: str, test_size: float = 0.2, val_size: float = 0.1,
               random_state: int = RANDOM_STATE, stratify: bool = True):
    """Split into train/val/test sets."""
    y = _prepare_target(df, target=target, make_binary=True)
    X = df.drop(columns=[target])
    strat = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                        random_state=random_state, stratify=strat)
    strat2 = y_train if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size,
                                                      random_state=random_state, stratify=strat2)
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_dataset_splits(data_csv: str | Path = DEFAULT_DATA_CSV,
                        ids_mapping_csv: Optional[str | Path] = DEFAULT_IDS_MAP,
                        target: str = "readmitted", make_binary: bool = True,
                        smote: bool = True, random_state: int = RANDOM_STATE):
    """High-level function to load, preprocess, split, and apply SMOTE."""
    df = load_raw_dataframe(data_csv=data_csv, ids_mapping_csv=ids_mapping_csv)
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found in dataset.")
    artifacts = build_preprocess_pipeline(df, target=target)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, target=target, random_state=random_state)

    if smote:
        model_pipe = ImbPipeline([
            ("preprocess", artifacts.pipeline),
            ("smote", SMOTE(random_state=random_state)),
        ])
    else:
        model_pipe = Pipeline([("preprocess", artifacts.pipeline)])

    X_train_t = model_pipe.named_steps["preprocess"].fit_transform(X_train)
    X_val_t = model_pipe.named_steps["preprocess"].transform(X_val)
    X_test_t = model_pipe.named_steps["preprocess"].transform(X_test)

    return X_train_t, y_train.values, X_val_t, y_val.values, X_test_t, y_test.values, artifacts.pipeline


if __name__ == "__main__":
    data_path = Path(DEFAULT_DATA_CSV)
    if data_path.exists():
        Xtr, ytr, Xv, yv, Xte, yte, pre = load_dataset_splits(
            data_csv=data_path, ids_mapping_csv=DEFAULT_IDS_MAP, smote=True)
        print("Shapes ->",
              "X_train:", Xtr.shape, "y_train:", ytr.shape,
              "X_val:", Xv.shape, "y_val:", yv.shape,
              "X_test:", Xte.shape, "y_test:", yte.shape)
    else:
        print(f"Dataset not found at {DEFAULT_DATA_CSV}. Please set 'data_csv' explicitly.")
