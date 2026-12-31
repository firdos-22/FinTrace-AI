from pathlib import Path

import joblib
import pandas as pd


# STEP 1: Load the actual trained transaction model

MODEL_PATH = Path("models/transaction_risk_model.joblib")


def load_transaction_model():

    artifact = joblib.load(MODEL_PATH)

    if (
        isinstance(artifact, dict)
        and "model" in artifact
        and "feature_columns" in artifact
    ):
        print("Transaction model loaded successfully!")
        return artifact

    raise ValueError("Unexpected transaction model format.")


# STEP 2: Prepare the transaction features

def prepare_transaction(transaction, feature_columns):

    input_df = pd.DataFrame([transaction])

    input_df = pd.get_dummies(
        input_df,
        columns=["type"],
        dtype=int
    )

    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return input_df


# STEP 3: Predict the transaction risk

def predict_transaction(transaction, artifact):

    model = artifact["model"]

    feature_columns = artifact["feature_columns"]

    input_df = prepare_transaction(
        transaction,
        feature_columns
    )

    probability = model.predict_proba(input_df)[0][1]

    if probability >= 0.50:
        risk = "HIGH"
    elif probability >= 0.25:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "risk_probability": round(float(probability), 4),
        "risk_level": risk
    }


# STEP 4: Test the trained model

if __name__ == "__main__":

    artifact = load_transaction_model()

    sample_transactions = [

        {
            "type": "PAYMENT",
            "amount": 500,
            "oldbalanceOrg": 10000,
            "newbalanceOrig": 9500,
            "oldbalanceDest": 0,
            "newbalanceDest": 0
        },

        {
            "type": "TRANSFER",
            "amount": 150000,
            "oldbalanceOrg": 150000,
            "newbalanceOrig": 0,
            "oldbalanceDest": 0,
            "newbalanceDest": 0
        },

        {
            "type": "CASH_OUT",
            "amount": 200000,
            "oldbalanceOrg": 200000,
            "newbalanceOrig": 0,
            "oldbalanceDest": 0,
            "newbalanceDest": 200000
        }
    ]

    print("\nFAIRGUARD AI - TRANSACTION RISK ANALYSIS")
    print("=" * 50)

    for index, transaction in enumerate(
        sample_transactions, start=1
    ):

        result = predict_transaction(
            transaction,
            artifact
        )

        print(f"\nTransaction {index}")
        print(f"Type: {transaction['type']}")
        print(f"Amount: {transaction['amount']}")
        print(
            "Risk probability: "
            f"{result['risk_probability']:.2%}"
        )
        print(f"Risk level: {result['risk_level']}")