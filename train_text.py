from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from mlflow_tracking import log_model_training_run

# 1. Define paths
DATA_PATH = Path("data/raw/SMSSpamCollection")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load dataset
df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    names=["label", "message"],
    encoding="utf-8"
)

df = df.drop_duplicates().dropna()

print("Total messages:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts())

# 3. Convert labels into numbers
# ham = normal message
# spam = suspicious/spam message
df["target"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["target"],
    test_size=0.20,
    random_state=42,
    stratify=df["target"]
)

# 5. Create NLP + ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])

# 6. Train the model
print("\nTraining NLP model...")
model.fit(X_train, y_train)

# 7. Test the model
predictions = model.predict(X_test)

metrics = {
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(
        precision_score(y_test, predictions)
    ),
    "recall": float(
        recall_score(y_test, predictions)
    ),
    "f1_score": float(
        f1_score(y_test, predictions)
    )
}

print("\n--- MODEL PERFORMANCE ---")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 8. Save trained model
joblib.dump(
    model,
    MODEL_DIR / "text_risk_model.joblib"
)

# 9. Save actual evaluation results
report_path = REPORT_DIR / "text_metrics.json"
with open(
    report_path,
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# 10. Log run to persistent local MLflow experiment (FairGuardAI)
model_path = MODEL_DIR / "text_risk_model.joblib"
tfidf_step = model.named_steps["tfidf"]
clf_step = model.named_steps["classifier"]
class_counts = {
    str(k): int(v) for k, v in df["label"].value_counts().items()
}

tracking_result = log_model_training_run(
    run_name="Communication Risk Model",
    model_type="TfidfVectorizer + LogisticRegression",
    dataset_name="UCI SMS Spam Collection",
    params={
        "algorithm": "TfidfVectorizer + LogisticRegression Pipeline",
        "tfidf_max_features": tfidf_step.max_features,
        "tfidf_ngram_range": list(tfidf_step.ngram_range),
        "tfidf_stop_words": tfidf_step.stop_words,
        "classifier_max_iter": clf_step.max_iter,
        "classifier_class_weight": clf_step.class_weight,
        "test_size": 0.20,
        "random_state": 42,
        "stratified": True,
        "dataset_size": len(df),
    },
    metrics=metrics,
    dataset_info={
        "dataset_path": str(DATA_PATH),
        "total_messages_after_cleanup": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_distribution": class_counts,
        "target_mapping": {"ham": 0, "spam": 1},
        "notes": (
            "SMS spam (label 1) is treated as a proxy for suspicious communication. "
            "average_precision is not computed in the existing baseline evaluation script "
            "and is intentionally omitted rather than invented."
        ),
    },
    tags={
        "modality": "text",
        "artifact_format": "sklearn_pipeline_joblib",
        "proxy_target": "sms_spam_as_suspicious_communication",
    },
    joblib_model_path=model_path,
    report_path=report_path,
    sklearn_estimator=model,
    sklearn_model_name="text_risk_pipeline",
    extra_notes=[
        "Production artifact models/text_risk_model.joblib stores the scikit-learn Pipeline directly.",
        "Logged both the unchanged joblib artifact and the MLflow sklearn Pipeline model.",
    ],
)
if tracking_result["ok"]:
    print(
        f"\nMLflow run logged: experiment='{tracking_result['experiment_name']}' "
        f"(id={tracking_result['experiment_id']}), run_id={tracking_result['run_id']}"
    )

# 11. Test example messages
examples = [
    "Hello, are we meeting tomorrow?",
    "URGENT! Your bank account will be blocked. Send your OTP now!",
    "Congratulations! You won a cash prize. Click here to claim."
]

print("\n--- SAMPLE PREDICTIONS ---")

for message in examples:
    probability = model.predict_proba([message])[0][1]

    print("\nMessage:", message)
    print("Spam probability:", round(probability * 100, 2), "%")

print("\nModel saved successfully!")