"""
evaluate.py
-----------

Evaluate trained models for the Hospital Readmission Prediction project.

- Loads the *saved preprocessing pipeline* and trained models from models/
- Re-creates RAW splits (train/val/test) using data.py (same random_state)
- Transforms the requested split with the saved preprocessor for consistency
- Computes metrics (ACC, PREC, REC, F1, ROC-AUC, PR-AUC)
- Saves JSON reports, optional prediction CSVs, and ROC/PR plots

Usage:
    python evaluate.py \
        --data_csv diabetic_data.csv \
        --ids_mapping_csv IDS_mapping.csv \
        --target readmitted \
        --split test \
        --models_dir models \
        --report_dir reports \
        --export_preds \
        --make_plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import joblib
import matplotlib.pyplot as plt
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

# Optional model libs (skip gracefully if missing)
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

try:
    import lightgbm as lgb
    _HAS_LGBM = True
except Exception:
    _HAS_LGBM = False

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

# ---- Project imports ----
from data import load_raw_dataframe, split_data


# ===================== Utils ===================== #
def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def compute_binary_metrics(y_true: np.ndarray, prob: np.ndarray, thr: float = 0.5) -> Dict[str, float]:
    prob = np.asarray(prob).reshape(-1)
    pred = (prob >= thr).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, prob))
    except Exception:
        metrics["roc_auc"] = float("nan")
    try:
        precision, recall, _ = precision_recall_curve(y_true, prob)
        metrics["pr_auc"] = float(auc(recall, precision))
    except Exception:
        metrics["pr_auc"] = float("nan")
    return metrics


def save_curves(y_true: np.ndarray, prob: np.ndarray, out_path_prefix: Path, title_prefix: str):
    # ROC
    fpr, tpr, _ = roc_curve(y_true, prob)
    roc_auc = roc_auc_score(y_true, prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"{title_prefix} ROC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path_prefix.with_suffix(".roc.png"))
    plt.close()

    # PR
    precision, recall, _ = precision_recall_curve(y_true, prob)
    pr_auc = auc(recall, precision)
    plt.figure()
    plt.plot(recall, precision, label=f"AUC={pr_auc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{title_prefix} PR")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path_prefix.with_suffix(".pr.png"))
    plt.close()


# ===================== Torch model (for loading) ===================== #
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


# ===================== Load models ===================== #
def load_models(models_dir: Path, input_dim: int):
    models = {}

    # RandomForest (joblib)
    rf_path = models_dir / "random_forest.joblib"
    if rf_path.exists():
        models["RandomForest"] = joblib.load(rf_path)

    # XGBoost (json saved via XGBClassifier.save_model)
    if _HAS_XGB:
        xgb_path = models_dir / "xgboost.json"
        if xgb_path.exists():
            xgb = XGBClassifier()
            xgb.load_model(str(xgb_path))
            models["XGBoost"] = xgb

    # LightGBM (Booster text file)
    if _HAS_LGBM:
        lgb_path = models_dir / "lightgbm.txt"
        if lgb_path.exists():
            booster = lgb.Booster(model_file=str(lgb_path))
            models["LightGBM"] = booster

    # PyTorch MLP (state_dict)
    if _HAS_TORCH:
        nn_path = models_dir / "nn_mlp.pt"
        if nn_path.exists():
            model = MLP(input_dim)
            model.load_state_dict(torch.load(nn_path, map_location="cpu"))
            model.eval()
            models["NeuralNet"] = model

    return models


# ===================== Predict with models ===================== #
def predict_with_model(name: str, model, X: np.ndarray) -> np.ndarray:
    if name == "LightGBM":
        # Booster interface returns probabilities directly
        return model.predict(X)
    elif name == "NeuralNet":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with torch.no_grad():
            tX = torch.tensor(X, dtype=torch.float32).to(device)
            logits = model(tX).cpu().numpy().reshape(-1)
            return 1 / (1 + np.exp(-logits))  # sigmoid
    else:
        # scikit/xgboost classifiers
        return model.predict_proba(X)[:, 1]


# ===================== Main ===================== #
def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate trained models on a chosen split.")
    ap.add_argument("--data_csv", type=str, default="diabetic_data.csv")
    ap.add_argument("--ids_mapping_csv", type=str, default="IDS_mapping.csv")
    ap.add_argument("--target", type=str, default="readmitted")
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--split", type=str, choices=["val", "test", "both"], default="test")
    ap.add_argument("--models_dir", type=str, default="models")
    ap.add_argument("--report_dir", type=str, default="reports")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--export_preds", action="store_true")
    ap.add_argument("--make_plots", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    models_dir = ensure_dir(args.models_dir)
    report_dir = ensure_dir(args.report_dir)

    # 1) Load saved preprocessor + (optional) feature names
    pre_path = models_dir / "preprocess.joblib"
    if not pre_path.exists():
        raise FileNotFoundError(f"Missing preprocessing artifact at: {pre_path}")
    preprocess = joblib.load(pre_path)

    feat_names_path = models_dir / "feature_names.json"
    if feat_names_path.exists():
        feature_names: List[str] = json.loads(feat_names_path.read_text())
    else:
        feature_names = [f"f{i}" for i in range(len(preprocess.get_feature_names_out()))]

    # 2) Load RAW data and split (must match random_state used in training)
    df = load_raw_dataframe(data_csv=args.data_csv, ids_mapping_csv=args.ids_mapping_csv)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df, target=args.target, random_state=args.random_state
    )

    # Choose split(s)
    splits = []
    if args.split in ("val", "both"):
        splits.append(("val", X_val, y_val))
    if args.split in ("test", "both"):
        splits.append(("test", X_test, y_test))

    # 3) Transform with the *saved* preprocessor for consistency
    results = {}
    for split_name, X_raw, y in splits:
        X = preprocess.transform(X_raw)
        input_dim = X.shape[1]

        # 4) Load available models
        models = load_models(models_dir, input_dim)

        # 5) Evaluate each model
        split_reports = {}
        for model_name, model in models.items():
            prob = predict_with_model(model_name, model, X)
            mets = compute_binary_metrics(y.values if hasattr(y, "values") else y, prob, thr=args.threshold)

            # Pretty console output
            print(f"\n==== [{split_name.upper()}] {model_name} ====")
            print({k: round(v, 4) if isinstance(v, (int, float)) and np.isfinite(v) else v for k, v in mets.items()})
            cm = confusion_matrix(y, (prob >= args.threshold).astype(int))
            print("Confusion matrix:\n", cm)
            print("Classification report:\n", classification_report(y, (prob >= args.threshold).astype(int), digits=4))

            # Save JSON report
            model_report_path = report_dir / f"{split_name}_{model_name}_report.json"
            model_report_path.write_text(json.dumps(mets, indent=2))

            # Save predictions if requested
            if args.export_preds:
                pred_path = report_dir / f"{split_name}_{model_name}_preds.csv"
                out = np.column_stack([prob, (prob >= args.threshold).astype(int)])
                header = "prob_1,pred_label"
                np.savetxt(pred_path, out, delimiter=",", header=header, comments="", fmt="%.6f")

            # Save curves if requested
            if args.make_plots:
                prefix = report_dir / f"{split_name}_{model_name}"
                save_curves(y, prob, prefix, f"{split_name.upper()} | {model_name}")

            split_reports[model_name] = mets

        results[split_name] = split_reports

    # 6) Master report
    (report_dir / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"\n✅ Evaluation complete. Reports saved to: {report_dir.resolve()}")


if __name__ == "__main__":
    main()
