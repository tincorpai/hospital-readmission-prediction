"""
train.py
--------

Train baseline models for the Hospital Readmission Prediction project:
- RandomForest (scikit-learn)
- XGBoost (xgboost)
- LightGBM (lightgbm)
- Neural Network (PyTorch MLP)

It loads features via data.load_dataset_splits(), evaluates on a held-out
validation set, prints metrics, and saves models + preprocessing artifacts.

Usage (defaults assume files are in the current dir):
    python train.py \
        --data_csv diabetic_data.csv \
        --ids_mapping_csv IDS_mapping.csv \
        --target readmitted \
        --no-smote  # (optional) disable SMOTE

Outputs:
    models/
        preprocess.joblib
        feature_names.json
        random_forest.joblib
        xgboost.json
        lightgbm.txt
        nn_mlp.pt
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils import check_random_state
import joblib

# Optional imports (skip gracefully if not installed)
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    _HAS_LGBM = True
except Exception:
    _HAS_LGBM = False

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

# Project imports
from data import load_dataset_splits


# ---------------------------- Utils ---------------------------- #
def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def compute_binary_metrics(y_true: np.ndarray, prob: np.ndarray, thr: float = 0.5) -> Dict[str, float]:
    """
    Compute common binary classification metrics from probabilities.
    """
    prob = np.asarray(prob).reshape(-1)
    pred = (prob >= thr).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
    # ROC-AUC (guard against degenerate single-class)
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, prob))
    except Exception:
        metrics["roc_auc"] = float("nan")

    # PR-AUC
    try:
        precision, recall, _ = precision_recall_curve(y_true, prob)
        metrics["pr_auc"] = float(auc(recall, precision))
    except Exception:
        metrics["pr_auc"] = float("nan")

    return metrics


def pretty_print_metrics(name: str, metrics: Dict[str, float], y_true: np.ndarray, prob: np.ndarray, thr: float = 0.5):
    pred = (np.asarray(prob).reshape(-1) >= thr).astype(int)
    print(f"\n==== {name} ====")
    print("Metrics:", {k: round(v, 4) if isinstance(v, (int, float)) and np.isfinite(v) else v for k, v in metrics.items()})
    print("Confusion matrix:\n", confusion_matrix(y_true, pred))
    print("Classification report:\n", classification_report(y_true, pred, digits=4))


# ---------------------------- Models ---------------------------- #
def train_random_forest(
    Xtr: np.ndarray, ytr: np.ndarray, Xval: np.ndarray, yval: np.ndarray, random_state: int
) -> Tuple[RandomForestClassifier, Dict[str, float], np.ndarray]:
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=random_state,
        class_weight="balanced_subsample",
    )
    rf.fit(Xtr, ytr)
    prob = rf.predict_proba(Xval)[:, 1]
    mets = compute_binary_metrics(yval, prob)
    return rf, mets, prob


def train_xgboost(
    Xtr: np.ndarray, ytr: np.ndarray, Xval: np.ndarray, yval: np.ndarray, random_state: int
):
    if not _HAS_XGB:
        print("⚠️ XGBoost not installed. Skipping XGBoost.")
        return None, None, None

    xgb = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        tree_method="hist",
    )
    xgb.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
    prob = xgb.predict_proba(Xval)[:, 1]
    mets = compute_binary_metrics(yval, prob)
    return xgb, mets, prob


def train_lightgbm(
    Xtr: np.ndarray, ytr: np.ndarray, Xval: np.ndarray, yval: np.ndarray, random_state: int
):
    if not _HAS_LGBM:
        print("⚠️ LightGBM not installed. Skipping LightGBM.")
        return None, None, None

    lgbm = LGBMClassifier(
        n_estimators=600,
        num_leaves=63,
        max_depth=-1,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="binary",
        random_state=random_state,
        n_jobs=-1,
    )
    lgbm.fit(Xtr, ytr, eval_set=[(Xval, yval)], eval_metric="binary_logloss")
    prob = lgbm.predict_proba(Xval)[:, 1]
    mets = compute_binary_metrics(yval, prob)
    return lgbm, mets, prob


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, pdrop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(pdrop),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(pdrop),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_nn(
    Xtr: np.ndarray, ytr: np.ndarray, Xval: np.ndarray, yval: np.ndarray, random_state: int, epochs: int = 15, batch_size: int = 256
):
    if not _HAS_TORCH:
        print("⚠️ PyTorch not installed. Skipping Neural Network.")
        return None, None, None

    rs = check_random_state(random_state)
    torch.manual_seed(int(rs.randint(0, 2**31 - 1)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32).to(device)
    ytr_t = torch.tensor(ytr, dtype=torch.float32).to(device)
    Xval_t = torch.tensor(Xval, dtype=torch.float32).to(device)
    yval_t = torch.tensor(yval, dtype=torch.float32).to(device)

    model = MLP(in_dim=Xtr.shape[1]).to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    def iterate(X, y, train=True):
        model.train(mode=train)
        idx = torch.randperm(X.shape[0], device=device)
        total = 0.0
        for start in range(0, X.shape[0], batch_size):
            sel = idx[start : start + batch_size]
            xb, yb = X[sel], y[sel]
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += float(loss.item()) * xb.size(0)
        return total / X.shape[0]

    # Train
    for ep in range(1, epochs + 1):
        tr_loss = iterate(Xtr_t, ytr_t, train=True)
        with torch.no_grad():
            val_loss = iterate(Xval_t, yval_t, train=False)
        if ep % 3 == 0 or ep == 1 or ep == epochs:
            print(f"[NN] Epoch {ep:02d} | train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}")

    # Validation prob
    with torch.no_grad():
        prob = torch.sigmoid(model(Xval_t)).cpu().numpy().reshape(-1)
    mets = compute_binary_metrics(yval, prob)
    return model, mets, prob


# ---------------------------- Main ---------------------------- #
def parse_args():
    ap = argparse.ArgumentParser(description="Train baseline models for readmission prediction.")
    ap.add_argument("--data_csv", type=str, default="diabetic_data.csv")
    ap.add_argument("--ids_mapping_csv", type=str, default="IDS_mapping.csv")
    ap.add_argument("--target", type=str, default="readmitted")
    ap.add_argument("--smote", dest="smote", action="store_true", default=True)
    ap.add_argument("--no-smote", dest="smote", action="store_false")
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--models_dir", type=str, default="models")
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = ensure_dir(args.models_dir)

    # Load data (returns transformed arrays and the fitted preprocess pipeline)
    Xtr, ytr, Xval, yval, Xte, yte, preprocess = load_dataset_splits(
        data_csv=args.data_csv,
        ids_mapping_csv=args.ids_mapping_csv,
        target=args.target,
        make_binary=True,
        smote=args.smote,
        random_state=args.random_state,
    )

    # Save preprocess artifacts
    joblib.dump(preprocess, out_dir / "preprocess.joblib")
    try:
        feat_names = list(preprocess.get_feature_names_out())
    except Exception:
        feat_names = [f"f{i}" for i in range(Xtr.shape[1])]
    (out_dir / "feature_names.json").write_text(json.dumps(feat_names, indent=2))

    # ---------------- Train: RandomForest ---------------- #
    rf, rf_mets, rf_prob = train_random_forest(Xtr, ytr, Xval, yval, args.random_state)
    pretty_print_metrics("RandomForest", rf_mets, yval, rf_prob)
    joblib.dump(rf, out_dir / "random_forest.joblib")

    # ---------------- Train: XGBoost ---------------- #
    xgb, xgb_mets, xgb_prob = train_xgboost(Xtr, ytr, Xval, yval, args.random_state)
    if _HAS_XGB and xgb is not None:
        pretty_print_metrics("XGBoost", xgb_mets, yval, xgb_prob)
        # Save using the JSON format for portability
        xgb.save_model(str(out_dir / "xgboost.json"))

    # ---------------- Train: LightGBM ---------------- #
    lgbm, lgbm_mets, lgbm_prob = train_lightgbm(Xtr, ytr, Xval, yval, args.random_state)
    if _HAS_LGBM and lgbm is not None:
        pretty_print_metrics("LightGBM", lgbm_mets, yval, lgbm_prob)
        # Text dump is portable; joblib also works
        lgbm.booster_.save_model(str(out_dir / "lightgbm.txt"))

    # ---------------- Train: Neural Net (PyTorch) ---------------- #
    nn_model, nn_mets, nn_prob = train_nn(Xtr, ytr, Xval, yval, args.random_state)
    if _HAS_TORCH and nn_model is not None:
        pretty_print_metrics("Neural Network (MLP)", nn_mets, yval, nn_prob)
        # Save state_dict
        torch.save(nn_model.state_dict(), out_dir / "nn_mlp.pt")

    print(f"\n✅ Training complete. Artifacts saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
