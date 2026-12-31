from agent_graph import (
    evidence_analysis_agent,
    decision_agent,
    final_response_agent,
)


def model_result(score, level, modality):
    return {
        "score": score,
        "risk_level": level,
        "modality": modality,
    }


def make_state(
    tx_score=None,
    tx_level=None,
    text_score=None,
    text_level=None,
    indicators=None,
    review="NO_OBVIOUS_INDICATOR",
):
    tx = (
        model_result(tx_score, tx_level, "transaction")
        if tx_score is not None
        else None
    )

    text = (
        model_result(text_score, text_level, "text")
        if text_score is not None
        else None
    )

    return {
        "transaction_result": tx,
        "text_result": text,
        "financial_indicators": indicators or [],
        "communication_review_level": review,
        "communication_limitations": [],
        "processing_errors": [],
        "validation_errors": [],
        "conflict_threshold": 0.40,
        "node_statuses": {},
    }


def run_decision(state):
    evidence = evidence_analysis_agent(state)
    state.update(evidence)

    decision = decision_agent(state)
    state.update(decision)

    return state


def test_normal_case():
    state = make_state(
        0.05, "LOW",
        0.10, "LOW",
    )

    result = run_decision(state)

    assert result["decision"] == "LOW_RISK_SUPPORT"


def test_priority_indicators_override_low_scores():
    state = make_state(
        0.02, "LOW",
        0.08, "LOW",
        indicators=[
            "urgency",
            "secrecy",
            "threats",
        ],
        review="PRIORITY_HUMAN_REVIEW",
    )

    result = run_decision(state)

    assert result["decision"] == "PRIORITY_HUMAN_REVIEW"


def test_conflicting_evidence():
    state = make_state(
        0.90, "HIGH",
        0.10, "LOW",
    )

    result = run_decision(state)

    assert result["evidence_status"] == "CONFLICT"
    assert result["decision"] == "EVIDENCE_CONFLICT_REVIEW"


def test_missing_transaction_evidence():
    state = make_state(
        text_score=0.10,
        text_level="LOW",
    )

    result = run_decision(state)

    assert result["evidence_status"] == "MISSING_MODALITY"
    assert result["decision"] == "INCOMPLETE_EVIDENCE_REVIEW"


def test_both_models_high():
    state = make_state(
        0.85, "HIGH",
        0.90, "HIGH",
    )

    result = run_decision(state)

    assert result["decision"] == "ELEVATED_RISK_SUPPORT"


def test_processing_failure_never_returns_low_risk():
    state = make_state(
        0.02, "LOW",
        0.05, "LOW",
    )

    state["processing_errors"] = [
        "Simulated model failure"
    ]

    result = run_decision(state)

    assert result["decision"] == "ASSESSMENT_ERROR"


def test_final_response_preserves_explainability():
    state = make_state(
        0.05, "LOW",
        0.10, "LOW",
        indicators=["urgency", "secrecy"],
        review="PRIORITY_HUMAN_REVIEW",
    )

    state = run_decision(state)
    response = final_response_agent(state)["final_response"]

    assert response["decision"] == "PRIORITY_HUMAN_REVIEW"
    assert response["financial_indicators"]
    assert response["reasoning"]
    assert response["recommended_next_action"]


def test_no_automatic_fraud_verdict():
    state = make_state(
        0.95, "HIGH",
        0.95, "HIGH",
    )

    result = run_decision(state)

    assert "CONFIRMED_FRAUD" not in result["decision"]
    assert "BLOCK_PAYMENT" not in result["decision"]
