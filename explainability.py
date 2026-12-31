
"""
FairGuard AI — Explainable AI Layer
Phase 8.2: Transaction Model Explainability

Explains individual Random Forest predictions using SHAP.
Does not retrain, modify, or overwrite model artifacts.
"""

from functools import lru_cache
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap


def _get_model(bundle: Dict[str, Any]):
    """Extract the estimator from the saved transaction bundle."""
    if not isinstance(bundle, dict):
        raise TypeError("Expected a transaction model bundle dictionary.")

    if "model" not in bundle:
        raise KeyError("Transaction bundle is missing 'model'.")

    return bundle["model"]


def _get_features(bundle: Dict[str, Any]) -> List[str]:
    """Read the feature order used during training."""
    features = bundle.get("feature_columns")

    if features is None:
        raise KeyError(
            "Transaction bundle is missing 'feature_columns'."
        )

    return list(features)


def _validate_input(
    transaction: Dict[str, Any],
    features: List[str]
) -> pd.DataFrame:
    """Create a single-row DataFrame in training feature order."""
    missing = [
        feature
        for feature in features
        if feature not in transaction
    ]

    if missing:
        raise ValueError(
            f"Missing transaction features: {missing}"
        )

    frame = pd.DataFrame(
        [[transaction[feature] for feature in features]],
        columns=features
    )

    if frame.isna().any().any():
        raise ValueError("Transaction contains missing values.")

    return frame


@lru_cache(maxsize=4)
def _build_explainer(model):
    """
    Cache the TreeExplainer to avoid rebuilding it for every prediction.
    Tree-path-dependent explanations require no separate background dataset.
    """
    return shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw"
    )


def _positive_class_index(model) -> int:
    """Locate the fraud class, conventionally encoded as 1."""
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Fraud class 1 not found. Model classes: {classes}"
        )

    return classes.index(1)


def _extract_shap_values(
    explanation,
    class_index: int
):
    """
    Extract SHAP values and expected value for the fraud class.
    Handles common binary tree output formats.
    """
    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)

    if values.ndim == 3:
        # Shape: samples × features × classes
        selected_values = values[0, :, class_index]

        if base_values.ndim == 2:
            selected_base = base_values[0, class_index]
        elif base_values.ndim == 1:
            selected_base = base_values[class_index]
        else:
            raise ValueError(
                f"Unexpected base value shape: {base_values.shape}"
            )

    elif values.ndim == 2:
        # Shape: samples × features
        selected_values = values[0]

        if base_values.ndim == 0:
            selected_base = base_values.item()
        elif base_values.size == 1:
            selected_base = base_values.reshape(-1)[0]
        else:
            raise ValueError(
                "Ambiguous single-output explanation. "
                "Cannot safely select the fraud class."
            )

    else:
        raise ValueError(
            f"Unsupported SHAP output shape: {values.shape}"
        )

    return (
        np.asarray(selected_values, dtype=float),
        float(selected_base)
    )


def explain_transaction(
    bundle: Dict[str, Any],
    transaction: Dict[str, Any],
    top_k: int = 6
) -> Dict[str, Any]:
    """
    Explain one transaction using the saved Random Forest.

    Parameters
    ----------
    bundle:
        Dictionary containing 'model' and 'feature_columns'.

    transaction:
        Dictionary containing the already prepared model input features.

    top_k:
        Maximum number of feature contributions to return.

    Returns
    -------
    JSON-compatible explanation dictionary.

    Important:
        This function expects model-ready feature values. If the existing
        prediction pipeline encodes categorical transaction types, pass
        those encoded values rather than unprocessed text.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    model = _get_model(bundle)
    features = _get_features(bundle)

    frame = _validate_input(transaction, features)
    class_index = _positive_class_index(model)

    probability = float(
        model.predict_proba(frame)[0, class_index]
    )

    explainer = _build_explainer(model)
    explanation = explainer(frame)

    contributions, base_value = _extract_shap_values(
        explanation,
        class_index
    )

    if len(contributions) != len(features):
        raise ValueError(
            "SHAP contribution count does not match feature count."
        )

    reconstructed_output = float(
        base_value + contributions.sum()
    )

    # Verify that the explanation reconstructs the actual model output.
    additivity_error = abs(
        reconstructed_output - probability
    )

    if not np.isclose(
        reconstructed_output,
        probability,
        rtol=1e-5,
        atol=1e-5
    ):
        raise RuntimeError(
            "SHAP additivity verification failed. "
            f"Model output={probability:.8f}, "
            f"SHAP output={reconstructed_output:.8f}"
        )

    ranked = sorted(
        zip(features, contributions),
        key=lambda item: abs(item[1]),
        reverse=True
    )

    feature_contributions = []

    for feature, contribution in ranked[:top_k]:
        value = float(contribution)

        if value > 0:
            direction = "increases"
        elif value < 0:
            direction = "decreases"
        else:
            direction = "neutral"

        feature_contributions.append({
            "feature": feature,
            "value": value,
            "direction": direction,
            "absolute_contribution": abs(value)
        })

    return {
        "method": "SHAP TreeExplainer",
        "target_class": 1,
        "model_output": probability,
        "base_value": base_value,
        "reconstructed_output": reconstructed_output,
        "additivity_error": additivity_error,
        "additivity_verified": True,
        "total_features": len(features),
        "displayed_features": len(feature_contributions),
        "feature_contributions": feature_contributions,
        "limitations": [
            "Explains the model prediction, not the true cause of fraud.",
            "Feature contributions depend on the trained model and its assumptions.",
            "Only the selected features are displayed; additivity uses all features.",
            "The underlying transaction dataset is synthetic.",
            "Human review remains necessary for consequential decisions."
        ]
    }


def format_transaction_explanation(
    result: Dict[str, Any]
) -> str:
    """Create a concise, human-readable explanation."""

    lines = [
        "FairGuard AI — Transaction Explanation",
        "-" * 45,
        f"Model fraud score: {result['model_output']:.2%}",
        f"Baseline output: {result['base_value']:.2%}",
        f"SHAP additivity verified: {result['additivity_verified']}",
        "",
        "Most influential features:"
    ]

    for item in result["feature_contributions"]:
        lines.append(
            f"- {item['feature']}: "
            f"{item['value']:+.6f} "
            f"({item['direction']} model output)"
        )

    lines.extend([
        "",
        "This explanation supports human review.",
        "It does not establish that fraud occurred."
    ])

    return "\n".join(lines)
