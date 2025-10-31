"""
features.py
------------

Feature engineering utilities for the Hospital Readmission Prediction project.

This module adds additional derived features to the cleaned dataset before modeling.

Key functionality:
- Compute encounter-level aggregates (e.g., number of medications, number of lab procedures)
- Encode readmission recency (binary/ordinal)
- Feature interaction examples
- Optional feature scaling (standardization or normalization)

Usage:
    from features import create_feature_set
    df_features = create_feature_set(df)
"""

from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler


__all__ = [
    "create_feature_set",
    "encode_temporal_features",
    "aggregate_by_patient",
    "flag_comorbidity",
    "encode_medication_intensity",
    "select_top_features",
]


# ---------------------- Utilities ---------------------- #
def _safe_div(numer: pd.Series, denom: pd.Series) -> pd.Series:
    """Elementwise safe division to avoid division by zero."""
    denom = denom.replace(0, np.nan)
    return numer / denom


def _cols_containing(df: pd.DataFrame, substrings: Iterable[str]) -> List[str]:
    """Return columns containing any of the substrings (case-insensitive)."""
    subs = tuple(s.lower() for s in substrings)
    return [c for c in df.columns if any(s in c.lower() for s in subs)]


# ---------------------- Core Feature Engineering ---------------------- #
def create_feature_set(
    df: pd.DataFrame,
    scale_numeric: bool = False,
    scaler_type: str = "standard",
) -> pd.DataFrame:
    """
    Create new features and optionally scale numeric ones.

    Args:
        df: Cleaned dataframe (e.g., from load_raw_dataframe in data.py).
        scale_numeric: Whether to scale numeric columns.
        scaler_type: 'standard' (z-score) or 'minmax'.

    Returns:
        DataFrame with added engineered features.
    """
    df = df.copy()

    # ---- Derived Counts ---- #
    # Count active medications across common diabetes-related medication columns.
    med_cols = _cols_containing(df, ["metformin", "glimepiride", "insulin", "pioglitazone"])
    if med_cols:
        df["num_medications_active"] = df[med_cols].apply(lambda x: (x.astype(str) != "No").sum(), axis=1)

    # Lab & procedure summaries
    if "num_lab_procedures" in df.columns and "num_medications" in df.columns:
        df["labs_per_medication"] = _safe_div(df["num_lab_procedures"], df["num_medications"] + 1)

    if "num_procedures" in df.columns and "num_lab_procedures" in df.columns:
        df["procedure_to_lab_ratio"] = _safe_div(df["num_procedures"], df["num_lab_procedures"] + 1)

    # ---- Binary flags ---- #
    if "change" in df.columns:
        df["change_flag"] = (df["change"].astype(str).str.lower() == "ch").astype(int)
    if "diabetesMed" in df.columns:
        df["diabetes_med_flag"] = (df["diabetesMed"].astype(str).str.lower() == "yes").astype(int)

    # ---- Readmission encoded ---- #
    if "readmitted" in df.columns:
        df["readmitted_binary"] = (df["readmitted"] == "<30").astype(int)
        df["readmitted_ordinal"] = df["readmitted"].map({"NO": 0, ">30": 1, "<30": 2})

    # ---- Example interaction features ---- #
    if {"age_num", "time_in_hospital"}.issubset(df.columns):
        df["age_hospital_interaction"] = df["age_num"] * df["time_in_hospital"]

    # ---- Optional scaling ---- #
    if scale_numeric:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            if scaler_type == "standard":
                scaler = StandardScaler()
            elif scaler_type == "minmax":
                scaler = MinMaxScaler()
            else:
                raise ValueError("scaler_type must be 'standard' or 'minmax'")
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df


# ---------------------- Additional Feature Blocks ---------------------- #
def encode_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode temporal/recency-based features related to hospital visits.
    """
    df = df.copy()

    if "time_in_hospital" in df.columns:
        df["long_stay_flag"] = (df["time_in_hospital"] > 7).astype(int)

    if "number_outpatient" in df.columns:
        thresh = df["number_outpatient"].median(skipna=True)
        df["high_outpatient_use"] = (df["number_outpatient"] > thresh).astype(int)

    if "number_emergency" in df.columns:
        df["frequent_emergency_flag"] = (df["number_emergency"] > 2).astype(int)

    return df


def aggregate_by_patient(df: pd.DataFrame, id_col: str = "patient_nbr") -> pd.DataFrame:
    """
    Aggregate multiple encounters into a single patient-level record.
    Uses mean for numeric features and mode for categorical.

    Args:
        df: Encounter-level dataframe.
        id_col: Patient identifier column.

    Returns:
        Patient-level aggregated dataframe.
    """
    df = df.copy()
    if id_col not in df.columns:
        raise ValueError(f"Column '{id_col}' not found in dataframe.")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    agg_dict: dict = {col: "mean" for col in num_cols}
    for col in cat_cols:
        # Use mode safely
        agg_dict[col] = lambda x: x.mode(dropna=True).iloc[0] if not x.mode(dropna=True).empty else np.nan

    df_agg = df.groupby(id_col, dropna=False).agg(agg_dict).reset_index()
    return df_agg


def flag_comorbidity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds flags for comorbidities based on diagnosis buckets.
    Expects columns like 'diag_1_bucket', 'diag_2_bucket', 'diag_3_bucket'.
    """
    df = df.copy()
    target_buckets = {
        "circulatory": "is_circulatory",
        "endocrine_nutritional_metabolic": "is_endocrine",
        "infectious": "is_infectious",
    }

    for col in ["diag_1_bucket", "diag_2_bucket", "diag_3_bucket"]:
        if col in df.columns:
            for bucket, suffix in target_buckets.items():
                df[f"{col}_{suffix}"] = (df[col] == bucket).astype(int)

    return df


def encode_medication_intensity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assigns a medication intensity score based on Up/Down/Steady/No status.
    Works on columns starting with common diabetes medication names.
    """
    df = df.copy()
    med_cols = [c for c in df.columns if c.lower().startswith(("metformin", "insulin", "glimepiride", "pioglitazone"))]
    mapping = {"Up": 2, "Steady": 1, "Down": -1, "No": 0}

    for col in med_cols:
        df[f"{col}_score"] = df[col].map(mapping)

    score_cols = [f"{c}_score" for c in med_cols if f"{c}_score" in df.columns]
    if score_cols:
        df["total_med_intensity"] = df[score_cols].sum(axis=1)

    return df


def select_top_features(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    top_n: int = 20,
) -> pd.Series:
    """
    Select the top-N most important features using a RandomForest model.

    Args:
        X: 2D array after preprocessing/encoding.
        y: 1D target array.
        feature_names: Names corresponding to columns in X.
        top_n: Number of features to return.

    Returns:
        pd.Series of feature importances (sorted desc) for the top-N.
    """
    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X, y)
    importances = pd.Series(model.feature_importances_, index=feature_names)
    return importances.sort_values(ascending=False).head(top_n)


# ---------------------- Quick Test Block ---------------------- #
if __name__ == "__main__":
    import os

    test_path = "diabetic_data.csv"
    if os.path.exists(test_path):
        sample = pd.read_csv(test_path).head(1000)
        sample = create_feature_set(sample, scale_numeric=False)
        sample = encode_temporal_features(sample)
        sample = flag_comorbidity(sample)
        sample = encode_medication_intensity(sample)
        print("✅ Feature engineering completed successfully!")
        print(
            "New columns added:",
            [c for c in sample.columns if any(k in c for k in ["flag", "ratio", "intensity"])],
        )
    else:
        print("⚠️ diabetic_data.csv not found — run in an environment with the dataset available.")
