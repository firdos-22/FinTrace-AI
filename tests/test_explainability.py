"""
FairGuard AI — Explainability Validation Tests
"""

import joblib
import numpy as np
import pytest

from explainability import explain_transaction


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(
        "models/transaction_risk_model.joblib"
    )


def make_transaction(bundle, transaction_type):
    values = {
        "amount": 200000,
        "oldbalanceOrg": 200000,
        "newbalanceOrig": 0,
        "oldbalanceDest": 0,
        "newbalanceDest": 200000,
    }

    for feature in bundle["feature_columns"]:
        if feature.startswith("type_"):
            values[feature] = int(
                feature == f"type_{transaction_type}"
            )

    return values


@pytest.mark.parametrize(
    "transaction_type",
    ["PAYMENT", "TRANSFER", "CASH_OUT"]
)
def test_shap_additivity(bundle, transaction_type):

    transaction = make_transaction(
        bundle,
        transaction_type
    )

    result = explain_transaction(
        bundle,
        transaction
    )

    assert result["additivity_verified"] is True

    assert np.isclose(
        result["model_output"],
        result["reconstructed_output"],
        atol=1e-5
    )

    assert result["additivity_error"] < 1e-5


def test_contributions_sorted(bundle):

    transaction = make_transaction(
        bundle,
        "TRANSFER"
    )

    result = explain_transaction(
        bundle,
        transaction
    )

    contributions = [
        item["absolute_contribution"]
        for item in result["feature_contributions"]
    ]

    assert contributions == sorted(
        contributions,
        reverse=True
    )


def test_missing_features_rejected(bundle):

    transaction = make_transaction(
        bundle,
        "PAYMENT"
    )

    del transaction["amount"]

    with pytest.raises(ValueError):
        explain_transaction(
            bundle,
            transaction
        )


def test_invalid_top_k_rejected(bundle):

    transaction = make_transaction(
        bundle,
        "TRANSFER"
    )

    with pytest.raises(ValueError):
        explain_transaction(
            bundle,
            transaction,
            top_k=0
        )


def test_explanation_contains_limitations(bundle):

    transaction = make_transaction(
        bundle,
        "CASH_OUT"
    )

    result = explain_transaction(
        bundle,
        transaction
    )

    assert result["method"] == "SHAP TreeExplainer"

    assert len(result["limitations"]) > 0

    assert result["total_features"] == len(
        bundle["feature_columns"]
    )