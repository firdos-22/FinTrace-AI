from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve


# ============================================================
# FAIRGUARD AI — RESEARCH EVALUATION ENGINE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "reports" / "research"

ORIGINAL_MODEL = (
    MODELS_DIR / "transaction_risk_model.joblib"
)

OPTIMIZED_MODEL = (
    MODELS_DIR / "transaction_optimized_candidate.joblib"
)

THRESHOLD = 0.50

TARGET_NAMES = [
    "isFraud",
    "is_fraud",
    "fraud",
    "Fraud",
    "Class",
    "class",
    "label",
    "target",
]


# ============================================================
# 1. DISCOVER EXISTING TEST DATA
# ============================================================

def discover_test_files():

    candidates = []

    for pattern in ("*.csv", "*.parquet"):

        for path in BASE_DIR.rglob(pattern):

            if any(
                part in {
                    ".venv",
                    "venv",
                    ".git",
                    "__pycache__",
                    "mlflow_data",
                }
                for part in path.parts
            ):
                continue

            name = path.name.lower()

            if any(
                word in name
                for word in (
                    "test",
                    "holdout",
                    "validation",
                    "split",
                )
            ):
                candidates.append(path)

    return sorted(set(candidates))


# ============================================================
# 2. LOAD VERIFIED TEST DATA
# ============================================================

def load_dataset(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".csv":
        data = pd.read_csv(path)

    elif path.suffix.lower() == ".parquet":
        data = pd.read_parquet(path)

    else:
        raise ValueError(
            "Only CSV and Parquet are supported."
        )

    target = next(
        (
            name
            for name in TARGET_NAMES
            if name in data.columns
        ),
        None,
    )

    if target is None:
        raise ValueError(
            "Fraud target column not found.\n"
            f"Available columns: {list(data.columns)}"
        )

    y = data[target].astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(
            "Fraud labels must be binary: 0 or 1."
        )

    if y.nunique() != 2:
        raise ValueError(
            "Evaluation requires both classes."
        )

    print(f"Dataset: {path.name}")
    print(f"Samples: {len(data):,}")
    print(f"Non-fraud: {(y == 0).sum():,}")
    print(f"Fraud: {(y == 1).sum():,}")
    print(f"Fraud prevalence: {y.mean():.6%}")

    return data, y, target


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

def load_model(path):

    bundle = joblib.load(path)

    if not isinstance(bundle, dict):
        raise TypeError(
            f"{path.name}: expected a model bundle."
        )

    if "model" not in bundle:
        raise KeyError(
            f"{path.name}: missing model."
        )

    if "feature_columns" not in bundle:
        raise KeyError(
            f"{path.name}: missing feature_columns."
        )

    model = bundle["model"]
    columns = list(bundle["feature_columns"])

    if 1 not in model.classes_:
        raise ValueError(
            "Positive fraud class 1 not found."
        )

    return model, columns


# ============================================================
# 4. MODEL INPUT PREPARATION
# ============================================================

def prepare_features(data, columns):

    prepared = pd.DataFrame(index=data.index)

    for feature in columns:

        if feature in data.columns:

            prepared[feature] = data[feature]

        elif feature.startswith("type_"):

            if "type" not in data.columns:
                raise KeyError(
                    f"Cannot construct {feature}: "
                    "transaction type is missing."
                )

            expected_type = feature[len("type_"):]

            prepared[feature] = (
                data["type"].astype(str)
                == expected_type
            ).astype(int)

        else:
            raise KeyError(
                f"Required feature missing: {feature}"
            )

    if prepared.isna().any().any():
        raise ValueError(
            "Model inputs contain missing values."
        )

    return prepared[columns]


def predict_fraud_probability(
    model,
    columns,
    data,
):

    X = prepare_features(data, columns)

    fraud_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(X)[
        :,
        fraud_index,
    ]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model returned non-finite probabilities."
        )

    return probabilities


# ============================================================
# 5. CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(
    name,
    y,
    probabilities,
    threshold=0.50,
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "model": name,
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "f2": float(
            fbeta_score(
                y,
                predictions,
                beta=2,
                zero_division=0,
            )
        ),
        "average_precision": float(
            average_precision_score(
                y,
                probabilities,
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y,
                probabilities,
            )
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ============================================================
# 6. PRECISION–RECALL CURVE
# ============================================================

def plot_precision_recall(y, results):

    plt.figure(figsize=(8, 6))

    for name, probabilities in results.items():

        precision, recall, _ = (
            precision_recall_curve(
                y,
                probabilities,
            )
        )

        ap = average_precision_score(
            y,
            probabilities,
        )

        plt.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{name} | AP={ap:.4f}",
        )

    prevalence = float(np.mean(y))

    plt.axhline(
        prevalence,
        linestyle="--",
        label=f"Prevalence = {prevalence:.6f}",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title(
        "FairGuard AI — Precision–Recall Curve"
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "precision_recall.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 7. CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    name,
    y,
    probabilities,
    threshold=0.50,
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(matrix)

    labels = [
        [
            f"True Negative\n{tn:,}",
            f"False Positive\n{fp:,}",
        ],
        [
            f"False Negative\n{fn:,}",
            f"True Positive\n{tp:,}",
        ],
    ]

    for row in range(2):
        for column in range(2):

            ax.text(
                column,
                row,
                labels[row][column],
                ha="center",
                va="center",
                fontsize=12,
                color=(
                    "white"
                    if matrix[row, column]
                    > matrix.max() / 2
                    else "black"
                ),
            )

    ax.set_xticks(
        [0, 1],
        ["Predicted Normal", "Predicted Fraud"],
    )

    ax.set_yticks(
        [0, 1],
        ["Actual Normal", "Actual Fraud"],
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    ax.set_title(
        f"{name}\n"
        f"Threshold = {threshold:.2f}"
    )

    fig.colorbar(image, ax=ax)
    plt.tight_layout()

    safe_name = name.lower().replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR
        / f"confusion_matrix_{safe_name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 8. THRESHOLD SENSITIVITY
# ============================================================

def threshold_analysis(
    name,
    y,
    probabilities,
):

    rows = []

    thresholds = np.arange(
        0.05,
        1.00,
        0.05,
    )

    for threshold in thresholds:

        metrics = calculate_metrics(
            name,
            y,
            probabilities,
            float(threshold),
        )

        rows.append(metrics)

    frame = pd.DataFrame(rows)

    safe_name = name.lower().replace(" ", "_")

    frame.to_csv(
        OUTPUT_DIR
        / f"threshold_analysis_{safe_name}.csv",
        index=False,
    )

    plt.figure(figsize=(9, 6))

    for metric in (
        "precision",
        "recall",
        "f1",
        "f2",
    ):

        plt.plot(
            frame["threshold"],
            frame[metric],
            marker="o",
            markersize=3,
            label=metric.upper(),
        )

    plt.xlabel("Decision threshold")
    plt.ylabel("Metric value")

    plt.title(
        f"{name} — Threshold Sensitivity"
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / f"threshold_analysis_{safe_name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return frame


# ============================================================
# 9. CALIBRATION ANALYSIS
# ============================================================

def plot_calibration(y, results):

    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    for name, probabilities in results.items():

        if name == "Majority Baseline":
            continue

        observed, predicted = calibration_curve(
            y,
            probabilities,
            n_bins=10,
            strategy="quantile",
        )

        brier = brier_score_loss(
            y,
            probabilities,
        )

        plt.plot(
            predicted,
            observed,
            marker="o",
            linewidth=2,
            label=f"{name} | Brier={brier:.4f}",
        )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraud fraction")

    plt.title(
        "FairGuard AI — Probability Calibration"
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "calibration_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 10. RUN COMPLETE RESEARCH EXPERIMENT
# ============================================================

def run_experiment(
    dataset_path,
    include_candidate=False,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data, y, target = load_dataset(
        dataset_path
    )

    print("\nLoading original transaction model...")

    original, original_columns = load_model(
        ORIGINAL_MODEL
    )

    original_probabilities = (
        predict_fraud_probability(
            original,
            original_columns,
            data,
        )
    )

    # Always-negative majority baseline.
    baseline_probabilities = np.zeros(
        len(y),
        dtype=float,
    )

    results = {
        "Majority Baseline": baseline_probabilities,
        "Original Random Forest": original_probabilities,
    }

    # Candidate comparison is explicitly optional.
    if include_candidate:

        if not OPTIMIZED_MODEL.exists():
            raise FileNotFoundError(
                OPTIMIZED_MODEL
            )

        print(
            "Loading separate optimized candidate..."
        )

        candidate, candidate_columns = load_model(
            OPTIMIZED_MODEL
        )

        candidate_probabilities = (
            predict_fraud_probability(
                candidate,
                candidate_columns,
                data,
            )
        )

        results["Optimized Candidate"] = (
            candidate_probabilities
        )

    # --------------------------------------------
    # Model comparison at common threshold.
    # --------------------------------------------

    summary = []

    for name, probabilities in results.items():

        metrics = calculate_metrics(
            name,
            y,
            probabilities,
            threshold=THRESHOLD,
        )

        summary.append(metrics)

        print("\n" + "=" * 55)
        print(name)
        print("=" * 55)

        for key, value in metrics.items():

            if key == "model":
                continue

            if isinstance(value, float):
                print(f"{key:22}: {value:.6f}")
            else:
                print(f"{key:22}: {value:,}")

        plot_confusion_matrix(
            name,
            y,
            probabilities,
            threshold=THRESHOLD,
        )

    summary_frame = pd.DataFrame(summary)

    summary_frame.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )

    # --------------------------------------------
    # Publication-style graphs.
    # --------------------------------------------

    print("\nGenerating precision-recall curve...")

    plot_precision_recall(
        y,
        results,
    )

    print("Generating calibration curve...")

    plot_calibration(
        y,
        results,
    )

    print("Generating threshold analysis...")

    for name, probabilities in results.items():

        if name == "Majority Baseline":
            continue

        threshold_analysis(
            name,
            y,
            probabilities,
        )

    # --------------------------------------------
    # Save experiment metadata.
    # --------------------------------------------

    metadata = {
        "dataset": str(
            Path(dataset_path).resolve()
        ),
        "samples": int(len(y)),
        "fraud_samples": int(y.sum()),
        "non_fraud_samples": int(
            len(y) - y.sum()
        ),
        "fraud_prevalence": float(y.mean()),
        "common_threshold": THRESHOLD,
        "models": list(results.keys()),
        "candidate_included": include_candidate,
        "target_column": target,
        "limitations": [
            "Results apply only to the supplied dataset.",
            "Dataset independence must be verified.",
            "Threshold tuning on this evaluation set is descriptive only.",
            "Transaction data may be synthetic.",
            "Calibration estimates are uncertain when positive samples are scarce.",
            "Results do not establish real-world deployment performance.",
        ],
    }

    with open(
        OUTPUT_DIR / "experiment_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("\n" + "=" * 55)
    print("RESEARCH EVALUATION COMPLETED")
    print("=" * 55)

    print(f"Output directory: {OUTPUT_DIR}")
    print("Original model unchanged.")
    print("No model retraining performed.")
    print("Dashboard unchanged.")
    print("LangGraph unchanged.")

    print("\nGenerated artifacts:")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"  - {path.name}")


# ============================================================
# 11. COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "FairGuard AI research evaluation engine"
        )
    )

    parser.add_argument(
        "--data",
        type=str,
        help="Path to verified held-out CSV or Parquet",
    )

    parser.add_argument(
        "--confirm-heldout",
        action="store_true",
        help=(
            "Confirm the dataset was not used "
            "for training or threshold selection."
        ),
    )

    parser.add_argument(
        "--compare-candidate",
        action="store_true",
        help=(
            "Compare the separate optimized candidate "
            "on the same independent test dataset."
        ),
    )

    args = parser.parse_args()

    if not args.data:

        print(
            "\nSearching for possible test datasets...\n"
        )

        candidates = discover_test_files()

        if candidates:

            for path in candidates:

                print(
                    path.relative_to(BASE_DIR)
                )

        else:

            print(
                "No test-named CSV or Parquet "
                "files were found."
            )

        print(
            "\nNo experiment was executed."
        )

        print(
            "Confirm the independent test dataset "
            "before running research evaluation."
        )

        return

    if not args.confirm_heldout:

        print(
            "\nEvaluation stopped."
        )

        print(
            "Dataset independence has not "
            "been confirmed."
        )

        print(
            "No experimental results generated."
        )

        return

    run_experiment(
        dataset_path=args.data,
        include_candidate=args.compare_candidate,
    )


if __name__ == "__main__":
    main()