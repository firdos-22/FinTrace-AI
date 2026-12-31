from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)

from mlflow_tracking import log_model_training_run

# 1. Paths
DATA_PATH = Path(
    "data/raw/PS_20174392719_1491204439457_log.csv"
)

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load dataset subset
print("Loading transaction dataset...")

df = pd.read_csv(DATA_PATH, nrows=300000)

print("Loaded transactions:", len(df))
print("\nFraud distribution:")
print(df["isFraud"].value_counts())

# 3. Select features
features = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

X = df[features].copy()
y = df["isFraud"]

# Convert transaction type into numeric columns
X = pd.get_dummies(
    X,
    columns=["type"],
    dtype=int
)

# 4. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Train model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=2,
    class_weight="balanced",
    n_jobs=2,
    random_state=42
)

print("\nTraining transaction model...")
model.fit(X_train, y_train)

# 6. Evaluate
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(
        precision_score(y_test, predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, predictions, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, predictions, zero_division=0)
    ),
    "average_precision": float(
        average_precision_score(y_test, probabilities)
    )
}

print("\n--- TRANSACTION MODEL PERFORMANCE ---")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 7. Save model and feature order
joblib.dump(
    {
        "model": model,
        "feature_columns": X.columns.tolist()
    },
    MODEL_DIR / "transaction_risk_model.joblib"
)

# 8. Save metrics
report_path = REPORT_DIR / "transaction_metrics.json"
with open(
    report_path,
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# 9. Log run to persistent local MLflow experiment (FairGuardAI)
model_path = MODEL_DIR / "transaction_risk_model.joblib"
class_counts = {
    str(k): int(v) for k, v in df["isFraud"].value_counts().items()
}

tracking_result = log_model_training_run(
    run_name="Transaction Risk Model",
    model_type="RandomForestClassifier",
    dataset_name="PaySim Synthetic Transactions (300k subset)",
    params={
        "algorithm": "RandomForestClassifier",
        "n_estimators": model.n_estimators,
        "max_depth": model.max_depth,
        "min_samples_leaf": model.min_samples_leaf,
        "class_weight": model.class_weight,
        "n_jobs": model.n_jobs,
        "random_state": model.random_state,
        "subset_rows": int(len(df)),
        "raw_features": features,
        "encoded_feature_count": int(len(X.columns)),
        "encoded_feature_columns": X.columns.tolist(),
        "test_size": 0.20,
        "stratified": True,
    },
    metrics=metrics,
    dataset_info={
        "dataset_path": str(DATA_PATH),
        "subset_rows": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_distribution": class_counts,
        "raw_features": features,
        "encoded_feature_columns": X.columns.tolist(),
        "notes": "PaySim is a synthetic, highly imbalanced transaction dataset.",
    },
    tags={
        "modality": "transaction",
        "artifact_format": "dict_with_model_and_feature_columns",
        "dataset_type": "synthetic_paysim",
    },
    joblib_model_path=model_path,
    report_path=report_path,
    sklearn_estimator=model,
    sklearn_model_name="transaction_rf_estimator",
    skops_trusted_types=["sklearn.tree._tree.Tree"],
    extra_notes=[
        "Production artifact models/transaction_risk_model.joblib is a dict {'model': RandomForestClassifier, 'feature_columns': list[str]}.",
        "MLflow's sklearn flavor cannot directly serialize the wrapper dict as a single self-contained estimator without losing feature_columns.",
        "Therefore, the exact production joblib dict artifact is logged under joblib_model/, and the underlying RandomForestClassifier estimator is logged separately under transaction_rf_estimator.",
    ],
)
if tracking_result["ok"]:
    print(
        f"\nMLflow run logged: experiment='{tracking_result['experiment_name']}' "
        f"(id={tracking_result['experiment_id']}), run_id={tracking_result['run_id']}"
    )

print("\nTransaction model saved successfully!")