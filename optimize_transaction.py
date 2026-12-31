"""Controlled transaction fraud model optimization for FairGuard AI (Phase 5).

This script runs leakage-free experiments on the exact 300,000-row PaySim
subset and feature preprocessing used in train_transaction.py:
  - Experiment A: Baseline RandomForestClassifier (default threshold 0.50)
  - Experiment B: Baseline RandomForestClassifier + validation threshold tuning
  - Experiment C: Alternative class-weighted RandomForestClassifier + threshold tuning
  - Experiment D: HistGradientBoostingClassifier + threshold tuning

Safety guarantees:
  - Never overwrites models/transaction_risk_model.joblib or reports/transaction_metrics.json.
  - Saves the selected experimental candidate to models/transaction_optimized_candidate.joblib.
  - Uses the held-out test set strictly once for final evaluation (never for tuning).
  - Runs completely offline without MLflow unless --mlflow is explicitly passed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Project paths & reproducible configuration (aligned with train_transaction.py)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
BASELINE_MODEL_PATH = PROJECT_ROOT / "models" / "transaction_risk_model.joblib"
BASELINE_METRICS_PATH = PROJECT_ROOT / "reports" / "transaction_metrics.json"
CANDIDATE_MODEL_PATH = PROJECT_ROOT / "models" / "transaction_optimized_candidate.joblib"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "optimization"

SUBSET_ROWS = 300_000
RAW_FEATURES = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
TARGET_COLUMN = "isFraud"
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_OF_TRAIN = 0.20  # 20% of the 80% train_full = 16% of total (48,000 rows)

# Threshold search configuration (validation set only)
THRESHOLD_CANDIDATES = [round(0.10 + 0.05 * i, 2) for i in range(13)]  # 0.10 .. 0.70
MIN_VAL_PRECISION = 0.30
DEFAULT_THRESHOLD = 0.50
SELECTION_RULE_TEXT = (
    f"Maximize validation recall subject to validation precision >= {MIN_VAL_PRECISION:.2f}; "
    "tie-break by validation F2-score, then validation precision, then higher threshold. "
    "Fallback if no threshold meets precision constraint: maximize validation F2-score "
    "(tie-break by validation precision, then higher threshold)."
)


# ---------------------------------------------------------------------------
# Experiment definitions (small, controlled, scikit-learn only)
# ---------------------------------------------------------------------------
def get_experiment_configs() -> List[Dict[str, Any]]:
    return [
        {
            "id": "Exp_A",
            "label": "Experiment A: Baseline RF (threshold=0.50)",
            "algorithm": "RandomForestClassifier",
            "params": {
                "n_estimators": 100,
                "max_depth": 15,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
                "n_jobs": 2,
                "random_state": RANDOM_STATE,
            },
            "tune_threshold": False,
            "reuse_model_from": None,
        },
        {
            "id": "Exp_B",
            "label": "Experiment B: Baseline RF (validation-tuned threshold)",
            "algorithm": "RandomForestClassifier",
            "params": {
                "n_estimators": 100,
                "max_depth": 15,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
                "n_jobs": 2,
                "random_state": RANDOM_STATE,
            },
            "tune_threshold": True,
            "reuse_model_from": "Exp_A",
        },
        {
            "id": "Exp_C",
            "label": "Experiment C: Alt-Weighted RF {0:1, 1:100} (validation-tuned)",
            "algorithm": "RandomForestClassifier",
            "params": {
                "n_estimators": 100,
                "max_depth": 15,
                "min_samples_leaf": 2,
                "class_weight": {0: 1, 1: 100},
                "n_jobs": 2,
                "random_state": RANDOM_STATE,
            },
            "tune_threshold": True,
            "reuse_model_from": None,
        },
        {
            "id": "Exp_D",
            "label": "Experiment D: HistGradientBoostingClassifier (validation-tuned)",
            "algorithm": "HistGradientBoostingClassifier",
            "params": {
                "max_iter": 200,
                "learning_rate": 0.05,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 20,
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
            },
            "tune_threshold": True,
            "reuse_model_from": None,
        },
    ]


def build_estimator(config: Dict[str, Any]) -> Any:
    algorithm = config["algorithm"]
    params = config["params"]
    if algorithm == "RandomForestClassifier":
        return RandomForestClassifier(**params)
    if algorithm == "HistGradientBoostingClassifier":
        return HistGradientBoostingClassifier(**params)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


# ---------------------------------------------------------------------------
# Data loading & leakage-free splitting
# ---------------------------------------------------------------------------
def load_and_split_data() -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.Series, pd.Series, pd.Series,
    Dict[str, Any],
]:
    """Reproduce exact 300k subset and held-out test set from train_transaction.py.

    Splits only the original training portion into train and validation sets so
    the held-out test set remains completely untouched until final evaluation.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Transaction dataset not found: {DATA_PATH}")

    print(f"Loading first {SUBSET_ROWS:,} rows from {DATA_PATH.name}...")
    df = pd.read_csv(DATA_PATH, nrows=SUBSET_ROWS)

    missing_cols = [c for c in RAW_FEATURES + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    X = pd.get_dummies(df[RAW_FEATURES].copy(), columns=["type"], dtype=int)
    y = df[TARGET_COLUMN].copy()

    # Exact outer split reproducing train_transaction.py's held-out test set
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Inner split strictly within training portion for threshold selection
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VAL_SIZE_OF_TRAIN,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )

    dataset_info = {
        "dataset_path": str(DATA_PATH),
        "subset_rows": int(len(df)),
        "total_class_distribution": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "train_rows": int(len(X_train)),
        "train_fraud_count": int(y_train.sum()),
        "val_rows": int(len(X_val)),
        "val_fraud_count": int(y_val.sum()),
        "test_rows": int(len(X_test)),
        "test_fraud_count": int(y_test.sum()),
        "raw_features": list(RAW_FEATURES),
        "encoded_feature_columns": X.columns.tolist(),
        "outer_test_size": TEST_SIZE,
        "inner_val_size_of_train": VAL_SIZE_OF_TRAIN,
        "random_state": RANDOM_STATE,
    }

    return X_train, X_val, X_test, y_train, y_val, y_test, dataset_info


# ---------------------------------------------------------------------------
# Metrics & validation-only threshold selection
# ---------------------------------------------------------------------------
def compute_metrics_at_threshold(
    y_true: pd.Series,
    y_proba: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2_score": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, y_proba)),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def select_threshold_on_validation(
    experiment_id: str,
    y_val: pd.Series,
    val_proba: np.ndarray,
) -> Tuple[float, bool, bool, Dict[str, Any], List[Dict[str, Any]]]:
    """Select decision threshold strictly on validation probabilities.

    Returns:
        (chosen_threshold, constraint_satisfied, fallback_used, chosen_val_metrics, sweep_rows)
    """
    sweep_rows: List[Dict[str, Any]] = []
    for threshold in THRESHOLD_CANDIDATES:
        m = compute_metrics_at_threshold(y_val, val_proba, threshold)
        satisfied = m["precision"] >= MIN_VAL_PRECISION
        sweep_rows.append(
            {
                "experiment_id": experiment_id,
                "threshold": threshold,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "f2_score": m["f2_score"],
                "accuracy": m["accuracy"],
                "false_positives": m["false_positives"],
                "false_negatives": m["false_negatives"],
                "true_positives": m["true_positives"],
                "constraint_satisfied": bool(satisfied),
                "selected": False,
                "_metrics": m,
            }
        )

    feasible = [r for r in sweep_rows if r["constraint_satisfied"]]
    if feasible:
        best_row = max(
            feasible,
            key=lambda r: (r["recall"], r["f2_score"], r["precision"], r["threshold"]),
        )
        constraint_satisfied = True
        fallback_used = False
    else:
        best_row = max(
            sweep_rows,
            key=lambda r: (r["f2_score"], r["precision"], r["threshold"]),
        )
        constraint_satisfied = False
        fallback_used = True

    best_row["selected"] = True
    chosen_metrics = best_row["_metrics"]
    cleaned_rows = [
        {k: v for k, v in r.items() if k != "_metrics"}
        for r in sweep_rows
    ]
    return (
        float(best_row["threshold"]),
        constraint_satisfied,
        fallback_used,
        chosen_metrics,
        cleaned_rows,
    )


def choose_best_candidate_on_validation(
    results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Select winning candidate strictly using validation metrics (no test peeking)."""
    feasible = [r for r in results if r["constraint_satisfied"]]
    pool = feasible if feasible else results

    if feasible:
        return max(
            pool,
            key=lambda r: (
                r["validation_metrics"]["recall"],
                r["validation_metrics"]["f2_score"],
                r["validation_metrics"]["average_precision"],
                r["validation_metrics"]["precision"],
            ),
        )
    return max(
        pool,
        key=lambda r: (
            r["validation_metrics"]["f2_score"],
            r["validation_metrics"]["average_precision"],
            r["validation_metrics"]["recall"],
        ),
    )


# ---------------------------------------------------------------------------
# Report & figure generation (actual experiment outputs only)
# ---------------------------------------------------------------------------
def save_precision_recall_plot(
    y_test: pd.Series,
    curve_data: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8.5, 6))
    for item in curve_data:
        precision_pts, recall_pts, _ = precision_recall_curve(y_test, item["test_proba"])
        plt.plot(
            recall_pts,
            precision_pts,
            linewidth=2.0,
            label=f"{item['label']} (AP={item['average_precision']:.4f})",
        )

    baseline_prevalence = float(y_test.mean())
    plt.axhline(
        y=baseline_prevalence,
        color="#64748b",
        linestyle="--",
        linewidth=1.2,
        label=f"No-skill prevalence ({baseline_prevalence:.4f})",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Held-Out Test Precision-Recall Curves (FairGuard AI Transaction Models)")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_confusion_matrix_plot(
    results: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
    for ax, res in zip(axes.ravel(), results):
        cm = np.array(res["test_metrics"]["confusion_matrix"])
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_title(
            f"{res['id']} (thr={res['selected_threshold']:.2f})\n"
            f"P={res['test_metrics']['precision']:.3f} | "
            f"R={res['test_metrics']['recall']:.3f} | "
            f"F2={res['test_metrics']['f2_score']:.3f}",
            fontsize=9.5,
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    f"{cm[row, col]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[row, col] > thresh else "black",
                    fontsize=10,
                    fontweight="bold",
                )

    plt.suptitle("Held-Out Test Confusion Matrix Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def write_markdown_summary(
    summary_path: Path,
    results: List[Dict[str, Any]],
    best_result: Dict[str, Any],
    dataset_info: Dict[str, Any],
    saved_baseline_ref: Optional[Dict[str, Any]],
    mlflow_status: List[Dict[str, Any]],
) -> None:
    lines = [
        "# FairGuard AI — Transaction Fraud Optimization Summary (Phase 5)",
        "",
        "## Dataset & Split Design",
        f"- Dataset path: `{dataset_info['dataset_path']}`",
        f"- Subset rows: `{dataset_info['subset_rows']:,}`",
        f"- Total class distribution: `{dataset_info['total_class_distribution']}`",
        f"- Training split (64%): `{dataset_info['train_rows']:,}` rows (`{dataset_info['train_fraud_count']}` fraud)",
        f"- Validation split (16%, threshold selection only): `{dataset_info['val_rows']:,}` rows (`{dataset_info['val_fraud_count']}` fraud)",
        f"- Held-out test split (20%, identical to `train_transaction.py`, untouched until final evaluation): `{dataset_info['test_rows']:,}` rows (`{dataset_info['test_fraud_count']}` fraud)",
        f"- Random state: `{dataset_info['random_state']}`",
        "",
        "## Threshold Selection Rule (Validation Only)",
        f"- Candidates: `{THRESHOLD_CANDIDATES}`",
        f"- Rule: {SELECTION_RULE_TEXT}",
        "",
        "## Held-Out Test Comparison",
        "",
        "| Experiment | Algorithm | Threshold | Val Constraint Met | Accuracy | Precision | Recall | F1 | F2 | AP | FP | FN | Train Time (s) |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in results:
        tm = r["test_metrics"]
        met_str = "Yes" if r["constraint_satisfied"] else ("No (fallback)" if r["fallback_used"] else "N/A (fixed)")
        lines.append(
            f"| {r['id']} | {r['algorithm']} | {r['selected_threshold']:.2f} | {met_str} | "
            f"{tm['accuracy']:.4f} | {tm['precision']:.4f} | {tm['recall']:.4f} | "
            f"{tm['f1_score']:.4f} | {tm['f2_score']:.4f} | {tm['average_precision']:.4f} | "
            f"{tm['false_positives']} | {tm['false_negatives']} | {r['training_time_seconds']:.2f} |"
        )

    if saved_baseline_ref:
        lines.extend(
            [
                "",
                "## Reference: Previously Saved Production Model (`reports/transaction_metrics.json`)",
                "Note: Trained previously by `train_transaction.py` on all 240,000 `X_train_full` rows with fixed threshold `0.50` (not overwritten).",
                f"- Accuracy: `{saved_baseline_ref.get('accuracy', 'N/A')}`",
                f"- Precision: `{saved_baseline_ref.get('precision', 'N/A')}`",
                f"- Recall: `{saved_baseline_ref.get('recall', 'N/A')}`",
                f"- F1-score: `{saved_baseline_ref.get('f1_score', 'N/A')}`",
                f"- Average precision: `{saved_baseline_ref.get('average_precision', 'N/A')}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Selected Candidate (Chosen Using Validation Metrics Only)",
            f"- Winner: **{best_result['label']}** (`{best_result['id']}`)",
            f"- Selected threshold: `{best_result['selected_threshold']:.2f}`",
            f"- Saved separately to: `{CANDIDATE_MODEL_PATH}`",
            f"- Production model `{BASELINE_MODEL_PATH}` was **not** overwritten.",
            "",
            "## MLflow Tracking Status",
        ]
    )

    if not mlflow_status:
        lines.append("- MLflow logging was not requested (run with `--mlflow` to log experiments).")
    else:
        for entry in mlflow_status:
            lines.append(
                f"- `{entry['run_name']}`: ok=`{entry['ok']}`, run_id=`{entry['run_id']}`, "
                f"error=`{entry['error']}`"
            )

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Optional MLflow logging (lazy import — never blocks local runs)
# ---------------------------------------------------------------------------
def log_results_to_mlflow(
    results: List[Dict[str, Any]],
    dataset_info: Dict[str, Any],
) -> List[Dict[str, Any]]:
    from mlflow_tracking import log_model_training_run

    statuses: List[Dict[str, Any]] = []
    report_json_path = OUTPUT_DIR / "model_comparison.json"

    for r in results:
        run_name = f"TxOpt - {r['id']} ({r['algorithm']}, thr={r['selected_threshold']:.2f})"
        params = dict(r["params"])
        params.update(
            {
                "experiment_id_label": r["id"],
                "algorithm": r["algorithm"],
                "selected_threshold": r["selected_threshold"],
                "tune_threshold": r["tune_threshold"],
                "val_constraint_min_precision": MIN_VAL_PRECISION,
                "val_constraint_satisfied": r["constraint_satisfied"],
                "fallback_used": r["fallback_used"],
                "train_rows": dataset_info["train_rows"],
                "val_rows": dataset_info["val_rows"],
                "test_rows": dataset_info["test_rows"],
            }
        )

        metrics = {
            f"test_{k}": float(r["test_metrics"][k])
            for k in (
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "f2_score",
                "average_precision",
                "false_positives",
                "false_negatives",
            )
        }
        metrics["val_precision"] = float(r["validation_metrics"]["precision"])
        metrics["val_recall"] = float(r["validation_metrics"]["recall"])
        metrics["val_f1_score"] = float(r["validation_metrics"]["f1_score"])
        metrics["val_f2_score"] = float(r["validation_metrics"]["f2_score"])
        metrics["val_average_precision"] = float(r["validation_metrics"]["average_precision"])
        metrics["training_time_seconds"] = float(r["training_time_seconds"])

        trusted_types = (
            ["sklearn.tree._tree.Tree"]
            if r["algorithm"] == "RandomForestClassifier"
            else None
        )

        status = log_model_training_run(
            run_name=run_name,
            model_type=r["algorithm"],
            dataset_name="PaySim Synthetic Transactions (300k subset, 64/16/20 split)",
            params=params,
            metrics=metrics,
            dataset_info=dataset_info,
            tags={
                "modality": "transaction",
                "phase": "phase5_optimization",
                "experiment_key": r["id"],
                "stage": "experimental_candidate",
            },
            joblib_model_path=None,
            report_path=report_json_path if report_json_path.exists() else None,
            sklearn_estimator=r["_estimator"],
            sklearn_model_name=f"tx_opt_{r['id'].lower()}",
            skops_trusted_types=trusted_types,
            extra_notes=[
                "Threshold selected strictly on the 48k validation split; test metrics evaluated once on the 60k held-out test set.",
                f"Selection rule: {SELECTION_RULE_TEXT}",
            ],
        )
        statuses.append(status)

    return statuses


# ---------------------------------------------------------------------------
# Dry-run inspection (no training, no MLflow, no file writes)
# ---------------------------------------------------------------------------
def run_dry_run() -> int:
    print("FAIRGUARD AI — PHASE 5 OPTIMIZATION DRY RUN")
    print("=" * 60)

    # 1. Check packages
    print("\n1. Package Availability Check")
    for pkg in ("pandas", "numpy", "sklearn", "joblib", "matplotlib", "mlflow"):
        found = importlib.util.find_spec(pkg) is not None
        print(f"   - {pkg}: {'OK' if found else 'MISSING'}")

    # 2. Check dataset compatibility (reads 5 rows only)
    print("\n2. Dataset Compatibility Check")
    if DATA_PATH.exists():
        sample = pd.read_csv(DATA_PATH, nrows=5)
        missing_cols = [c for c in RAW_FEATURES + [TARGET_COLUMN] if c not in sample.columns]
        print(f"   - Path: {DATA_PATH} (FOUND, {DATA_PATH.stat().st_size / (1024**2):.1f} MB)")
        print(f"   - Required columns present: {len(missing_cols) == 0}")
        if missing_cols:
            print(f"   - Missing columns: {missing_cols}")
        print(f"   - Target column sample values: {sample[TARGET_COLUMN].tolist()}")
    else:
        print(f"   - Path: {DATA_PATH} (MISSING)")

    # 3. Check existing baseline model & metrics (read-only)
    print("\n3. Existing Production Baseline Check (read-only)")
    if BASELINE_MODEL_PATH.exists():
        artifact = joblib.load(BASELINE_MODEL_PATH)
        keys = list(artifact.keys()) if isinstance(artifact, dict) else type(artifact).__name__
        print(f"   - Baseline model: {BASELINE_MODEL_PATH} (FOUND, format={keys})")
        if isinstance(artifact, dict) and "feature_columns" in artifact:
            print(f"   - Feature columns ({len(artifact['feature_columns'])}): {artifact['feature_columns']}")
    else:
        print(f"   - Baseline model: {BASELINE_MODEL_PATH} (MISSING)")

    if BASELINE_METRICS_PATH.exists():
        ref_metrics = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))
        print(f"   - Baseline metrics: {BASELINE_METRICS_PATH} -> {ref_metrics}")
    else:
        print(f"   - Baseline metrics: {BASELINE_METRICS_PATH} (MISSING)")

    # 4. Output directories check (no writes performed during dry-run)
    print("\n4. Output Locations Check (not modified during dry run)")
    print(f"   - Reports output dir: {OUTPUT_DIR} (exists={OUTPUT_DIR.exists()})")
    print(f"   - Candidate model path: {CANDIDATE_MODEL_PATH} (exists={CANDIDATE_MODEL_PATH.exists()})")
    print(f"   - Protected production model: {BASELINE_MODEL_PATH} (will NOT be overwritten)")

    # 5. Planned experiment matrix
    print("\n5. Planned Controlled Experiments")
    print(f"   - Data subset: {SUBSET_ROWS:,} rows | random_state={RANDOM_STATE}")
    print(f"   - Outer split: 80% train_full (240,000) / 20% untouched test (60,000)")
    print(f"   - Inner split: 80% train (192,000) / 20% validation (48,000)")
    print(f"   - Threshold candidates (validation only): {THRESHOLD_CANDIDATES}")
    print(f"   - Selection rule: {SELECTION_RULE_TEXT}")
    for cfg in get_experiment_configs():
        reuse_note = f" [reuses fitted {cfg['reuse_model_from']}]" if cfg["reuse_model_from"] else ""
        print(f"   - {cfg['label']}{reuse_note}")
        print(f"       algorithm={cfg['algorithm']}, params={cfg['params']}")

    print("\nDry run completed cleanly. No models trained, no files written, MLflow not started.")
    return 0


# ---------------------------------------------------------------------------
# Full optimization execution
# ---------------------------------------------------------------------------
def run_optimization(enable_mlflow: bool = False) -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, dataset_info = load_and_split_data()
    print(
        f"Split ready | train={dataset_info['train_rows']:,} "
        f"(fraud={dataset_info['train_fraud_count']}) | "
        f"val={dataset_info['val_rows']:,} "
        f"(fraud={dataset_info['val_fraud_count']}) | "
        f"test={dataset_info['test_rows']:,} "
        f"(fraud={dataset_info['test_fraud_count']})"
    )

    saved_baseline_ref: Optional[Dict[str, Any]] = None
    if BASELINE_METRICS_PATH.exists():
        saved_baseline_ref = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))

    fitted_estimators: Dict[str, Any] = {}
    val_probas: Dict[str, np.ndarray] = {}
    test_probas: Dict[str, np.ndarray] = {}
    fit_times: Dict[str, float] = {}

    results: List[Dict[str, Any]] = []
    all_threshold_rows: List[Dict[str, Any]] = []
    pr_curve_data: List[Dict[str, Any]] = []
    seen_pr_models = set()

    for cfg in get_experiment_configs():
        exp_id = cfg["id"]
        reuse_id = cfg["reuse_model_from"]
        print(f"\n--- Running {cfg['label']} ---")

        if reuse_id is not None:
            estimator = fitted_estimators[reuse_id]
            val_proba = val_probas[reuse_id]
            test_proba = test_probas[reuse_id]
            train_time = 0.0
            source_fit_time = fit_times[reuse_id]
            print(f"Reusing fitted estimator from {reuse_id} (fit time={source_fit_time:.2f}s).")
        else:
            estimator = build_estimator(cfg)
            t0 = time.perf_counter()
            estimator.fit(X_train, y_train)
            train_time = time.perf_counter() - t0
            val_proba = estimator.predict_proba(X_val)[:, 1]
            test_proba = estimator.predict_proba(X_test)[:, 1]
            fitted_estimators[exp_id] = estimator
            val_probas[exp_id] = val_proba
            test_probas[exp_id] = test_proba
            fit_times[exp_id] = train_time
            source_fit_time = train_time
            print(f"Training completed in {train_time:.2f}s.")

        if cfg["tune_threshold"]:
            (
                chosen_threshold,
                constraint_satisfied,
                fallback_used,
                val_metrics,
                sweep_rows,
            ) = select_threshold_on_validation(exp_id, y_val, val_proba)
            all_threshold_rows.extend(sweep_rows)
            print(
                f"Validation threshold selected: {chosen_threshold:.2f} "
                f"(precision>={MIN_VAL_PRECISION:.2f} satisfied={constraint_satisfied}, "
                f"fallback={fallback_used})"
            )
        else:
            chosen_threshold = DEFAULT_THRESHOLD
            val_metrics = compute_metrics_at_threshold(y_val, val_proba, chosen_threshold)
            constraint_satisfied = val_metrics["precision"] >= MIN_VAL_PRECISION
            fallback_used = False
            print(f"Fixed default threshold: {chosen_threshold:.2f}")

        # Single final evaluation on untouched held-out test set
        test_metrics = compute_metrics_at_threshold(y_test, test_proba, chosen_threshold)
        print(
            f"Test metrics | Acc={test_metrics['accuracy']:.4f} | "
            f"P={test_metrics['precision']:.4f} | R={test_metrics['recall']:.4f} | "
            f"F1={test_metrics['f1_score']:.4f} | F2={test_metrics['f2_score']:.4f} | "
            f"AP={test_metrics['average_precision']:.4f} | "
            f"FP={test_metrics['false_positives']} | FN={test_metrics['false_negatives']}"
        )

        results.append(
            {
                "id": exp_id,
                "label": cfg["label"],
                "algorithm": cfg["algorithm"],
                "params": cfg["params"],
                "tune_threshold": cfg["tune_threshold"],
                "selected_threshold": chosen_threshold,
                "constraint_satisfied": bool(constraint_satisfied),
                "fallback_used": bool(fallback_used),
                "validation_selection_rule": SELECTION_RULE_TEXT if cfg["tune_threshold"] else "Fixed default threshold 0.50",
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
                "training_time_seconds": round(float(train_time), 4),
                "source_fit_time_seconds": round(float(source_fit_time), 4),
                "_estimator": estimator,
            }
        )

        # Avoid plotting identical curve twice for A and B
        model_key = reuse_id or exp_id
        if model_key not in seen_pr_models:
            seen_pr_models.add(model_key)
            pr_label = (
                "Baseline RF (Exp A/B)"
                if model_key == "Exp_A"
                else f"{exp_id}: {cfg['algorithm']}"
            )
            pr_curve_data.append(
                {
                    "label": pr_label,
                    "test_proba": test_proba,
                    "average_precision": test_metrics["average_precision"],
                }
            )

    # Select winning candidate strictly using validation metrics
    best_result = choose_best_candidate_on_validation(results)
    print(
        f"\nSelected candidate (by validation metrics): {best_result['label']} "
        f"| threshold={best_result['selected_threshold']:.2f}"
    )

    # Save candidate artifact separately (never overwrite production model)
    candidate_bundle = {
        "model": best_result["_estimator"],
        "feature_columns": dataset_info["encoded_feature_columns"],
        "threshold": float(best_result["selected_threshold"]),
        "experiment_id": best_result["id"],
        "experiment_label": best_result["label"],
        "experiment_config": best_result["params"],
        "validation_selection_rule": best_result["validation_selection_rule"],
        "validation_constraint_satisfied": best_result["constraint_satisfied"],
        "validation_metrics": best_result["validation_metrics"],
        "test_metrics": best_result["test_metrics"],
        "dataset_info": dataset_info,
        "random_seed": RANDOM_STATE,
    }
    joblib.dump(candidate_bundle, CANDIDATE_MODEL_PATH)
    print(f"Saved candidate model artifact to: {CANDIDATE_MODEL_PATH}")

    # Save CSV/JSON comparison outputs
    flat_rows = []
    for r in results:
        tm = r["test_metrics"]
        vm = r["validation_metrics"]
        flat_rows.append(
            {
                "experiment_id": r["id"],
                "label": r["label"],
                "algorithm": r["algorithm"],
                "selected_threshold": r["selected_threshold"],
                "val_constraint_satisfied": r["constraint_satisfied"],
                "fallback_used": r["fallback_used"],
                "val_precision": vm["precision"],
                "val_recall": vm["recall"],
                "val_f1_score": vm["f1_score"],
                "val_f2_score": vm["f2_score"],
                "val_average_precision": vm["average_precision"],
                "test_accuracy": tm["accuracy"],
                "test_precision": tm["precision"],
                "test_recall": tm["recall"],
                "test_f1_score": tm["f1_score"],
                "test_f2_score": tm["f2_score"],
                "test_average_precision": tm["average_precision"],
                "test_true_negatives": tm["true_negatives"],
                "test_false_positives": tm["false_positives"],
                "test_false_negatives": tm["false_negatives"],
                "test_true_positives": tm["true_positives"],
                "training_time_seconds": r["training_time_seconds"],
                "source_fit_time_seconds": r["source_fit_time_seconds"],
            }
        )

    pd.DataFrame(flat_rows).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(all_threshold_rows).to_csv(OUTPUT_DIR / "threshold_analysis.csv", index=False)

    serializable_results = [
        {k: v for k, v in r.items() if k != "_estimator"}
        for r in results
    ]
    comparison_payload = {
        "dataset_info": dataset_info,
        "selection_rule": SELECTION_RULE_TEXT,
        "threshold_candidates": THRESHOLD_CANDIDATES,
        "saved_baseline_reference": saved_baseline_ref,
        "selected_candidate_id": best_result["id"],
        "candidate_model_path": str(CANDIDATE_MODEL_PATH),
        "experiments": serializable_results,
    }
    (OUTPUT_DIR / "model_comparison.json").write_text(
        json.dumps(comparison_payload, indent=4),
        encoding="utf-8",
    )

    # Save genuine figures
    save_precision_recall_plot(
        y_test,
        pr_curve_data,
        OUTPUT_DIR / "precision_recall_curves.png",
    )
    save_confusion_matrix_plot(
        results,
        OUTPUT_DIR / "confusion_matrix_comparison.png",
    )

    # Optional MLflow logging (only when --mlflow is explicitly supplied)
    mlflow_status: List[Dict[str, Any]] = []
    if enable_mlflow:
        print("\nLogging optimization runs to MLflow (--mlflow enabled)...")
        mlflow_status = log_results_to_mlflow(results, dataset_info)

    write_markdown_summary(
        OUTPUT_DIR / "experiment_summary.md",
        results,
        best_result,
        dataset_info,
        saved_baseline_ref,
        mlflow_status,
    )

    print(f"\nAll Phase 5 optimization outputs saved under: {OUTPUT_DIR}")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FairGuard AI Phase 5: Controlled transaction fraud model optimization."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect dataset, model, packages, and planned experiments without training or starting MLflow.",
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Optionally log optimization runs to the local persistent MLflow experiment.",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run()
    return run_optimization(enable_mlflow=args.mlflow)


if __name__ == "__main__":
    sys.exit(main())
