from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline


# STEP 1: Load the saved SMS text risk model
# The text model is saved directly as a scikit-learn Pipeline
# containing two steps: "tfidf" (TfidfVectorizer) and "classifier" (LogisticRegression).
MODEL_PATH = Path(__file__).resolve().parent / "models" / "text_risk_model.joblib"


def load_text_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Text model file not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    if isinstance(model, Pipeline) and hasattr(model, "predict_proba"):
        print("Text model loaded successfully!")
        return model

    raise ValueError("Unexpected text model format.")


# STEP 2: Convert suspicious-communication probability into a risk level
# Uses the same thresholds as predict_transaction.py for consistency.
def get_risk_level(score):
    if score >= 0.50:
        return "HIGH"
    elif score >= 0.25:
        return "MEDIUM"
    else:
        return "LOW"


# STEP 3: Predict suspicious-communication risk for a custom SMS message
# Note: SMS spam (class label 1) is used as a proxy for suspicious communication.
def predict_text(message, model=None):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Input message must be a non-empty string.")

    if model is None:
        model = load_text_model()

    # Locate the probability column for class 1 (spam / suspicious proxy)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f"Expected class label 1 (spam) in model classes, found: {classes}")

    spam_index = classes.index(1)
    probabilities = model.predict_proba([message.strip()])[0]
    spam_score = float(probabilities[spam_index])

    return {
        "modality": "text",
        "score": round(spam_score, 4),
        "risk_level": get_risk_level(spam_score),
    }


# STEP 4: Run demonstration predictions
if __name__ == "__main__":
    model = load_text_model()

    sample_messages = [
        "Hi, are we still meeting at the library at 4 PM tomorrow?",
        "URGENT! Your bank account will be blocked today. Share your OTP immediately to verify.",
        "Congratulations! You won a FREE cash prize. Call now or click the link to claim your reward!",
    ]

    print("\nFAIRGUARD AI - TEXT RISK ANALYSIS")
    print("=" * 50)
    print("Note: SMS spam probability is used as a proxy for suspicious communication.")

    for index, message in enumerate(sample_messages, start=1):
        result = predict_text(message, model)

        print(f"\nMessage {index}")
        print(f"Text: {message}")
        print(f"Modality: {result['modality']}")
        print(f"Score (spam/suspicious proxy): {result['score']:.2%}")
        print(f"Risk level: {result['risk_level']}")
        print(f"Result dict: {result}")
