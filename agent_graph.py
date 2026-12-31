"""LangGraph agentic multimodal orchestration for FairGuard AI (Phase 7).

Integrates communication_intelligence.py into the existing 6-node workflow:
  1. input_validation
  2. transaction_risk     (original models/transaction_risk_model.joblib default)
  3. communication_risk   (analyze_communication: SMS spam proxy + rule indicators)
  4. evidence_analysis
  5. decision
  6. final_response

Scientific guardrails:
  - SMS spam probability (UCI SMSSpamCollection) is NOT financial exploitation probability.
  - Rule-based indicators are transparent heuristics, NOT learned confidence scores.
  - The 0.40 score-difference threshold is a manually chosen heuristic, NOT a learned fusion rule.
  - Optimized transaction candidate (models/transaction_optimized_candidate.joblib) is NOT promoted.
  - No automatic transaction blocking and no definitive fraud verdicts.
"""

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from communication_intelligence import analyze_communication
from predict_text import load_text_model
from predict_transaction import load_transaction_model, predict_transaction


# Manually chosen heuristic threshold for flagging score disagreement.
# NOTE: Transaction fraud probability (PaySim) and SMS spam probability
# (UCI SMS Spam Collection) estimate DIFFERENT target labels on independent
# datasets. They are not calibrated or directly comparable probabilities.
DEFAULT_CONFLICT_THRESHOLD = 0.40

REQUIRED_TRANSACTION_FIELDS = (
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

NUMERIC_TRANSACTION_FIELDS = (
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

STANDARD_LIMITATIONS = [
    "Outputs represent decision-support risk indicators, NOT confirmed fraud or legal verdicts.",
    "FairGuard AI does not automatically block payments; all escalations support human investigation.",
    "Transaction fraud probability (PaySim synthetic data) and SMS spam probability (UCI SMSSpamCollection proxy) estimate different target labels on independent, unpaired datasets.",
    "Rule-based financial exploitation indicators are transparent heuristics, NOT learned probabilities or calibrated confidence scores.",
    f"The {DEFAULT_CONFLICT_THRESHOLD:.2f} score-difference conflict threshold is a manually chosen heuristic, not a learned or validated multimodal fusion rule.",
    "The original transaction model (models/transaction_risk_model.joblib) remains active by default; the experimental optimized candidate is intentionally not promoted.",
]


# Lazy model caches so each joblib artifact is loaded only once per process.
_TRANSACTION_ARTIFACT = None
_TEXT_MODEL = None


def get_transaction_artifact():
    global _TRANSACTION_ARTIFACT
    if _TRANSACTION_ARTIFACT is None:
        _TRANSACTION_ARTIFACT = load_transaction_model()
    return _TRANSACTION_ARTIFACT


def get_text_model():
    global _TEXT_MODEL
    if _TEXT_MODEL is None:
        _TEXT_MODEL = load_text_model()
    return _TEXT_MODEL


# Shared workflow state passed between LangGraph nodes.
class FairGuardState(TypedDict, total=False):
    # Inputs
    transaction: Optional[Dict[str, Any]]
    message: Optional[str]
    conflict_threshold: float

    # Validation outputs
    is_valid: bool
    validation_errors: List[str]
    processing_errors: List[str]
    available_modalities: List[str]
    missing_evidence: List[str]

    # Modality outputs (existing fields preserved)
    transaction_result: Optional[Dict[str, Any]]
    text_result: Optional[Dict[str, Any]]

    # Extended communication intelligence fields
    communication_analysis: Optional[Dict[str, Any]]
    spam_probability: Optional[float]
    spam_risk_level: Optional[str]
    financial_indicators: List[str]
    masked_evidence_snippets: List[Dict[str, str]]
    communication_review_level: Optional[str]
    communication_limitations: List[str]

    # Evidence analysis outputs
    evidence_status: str
    score_difference: Optional[float]
    escalation_reasons: List[str]

    # Decision & response outputs
    decision: str
    reasoning: str
    recommended_next_action: str
    limitations: List[str]
    node_statuses: Dict[str, str]
    final_response: Dict[str, Any]


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _update_node_status(
    state: FairGuardState, node_name: str, status: str
) -> Dict[str, str]:
    statuses = dict(state.get("node_statuses", {}))
    statuses[node_name] = status
    return statuses


# Node 1: Input Validation Agent
def input_validation_agent(state: FairGuardState) -> Dict[str, Any]:
    transaction = state.get("transaction")
    message = state.get("message")
    threshold = state.get("conflict_threshold", DEFAULT_CONFLICT_THRESHOLD)

    errors: List[str] = []
    available: List[str] = []

    if not _is_valid_number(threshold) or not (0.0 <= float(threshold) <= 1.0):
        errors.append("conflict_threshold must be a number between 0.0 and 1.0.")
        threshold = DEFAULT_CONFLICT_THRESHOLD

    # Validate optional transaction input
    if transaction is not None:
        if not isinstance(transaction, dict):
            errors.append("Transaction input must be a dictionary.")
        else:
            missing_fields = [
                field for field in REQUIRED_TRANSACTION_FIELDS
                if field not in transaction
            ]
            if missing_fields:
                errors.append(
                    f"Transaction is missing required fields: {', '.join(missing_fields)}."
                )
            else:
                tx_type = transaction.get("type")
                if not isinstance(tx_type, str) or not tx_type.strip():
                    errors.append("Transaction 'type' must be a non-empty string.")
                elif any(
                    not _is_valid_number(transaction.get(field))
                    for field in NUMERIC_TRANSACTION_FIELDS
                ):
                    errors.append(
                        "Transaction amount and balance fields must be numeric."
                    )
                else:
                    available.append("transaction")

    # Validate optional communication message input
    if message is not None:
        if not isinstance(message, str) or not message.strip():
            errors.append("Communication message must be a non-empty string.")
        else:
            available.append("text")

    if not available and not errors:
        errors.append(
            "At least one input modality (transaction or message) is required."
        )

    missing_evidence = [m for m in ("transaction", "text") if m not in available]
    statuses = _update_node_status({}, "input_validation", "EXECUTED")
    if not available:
        statuses["transaction_risk"] = "SKIPPED"
        statuses["communication_risk"] = "SKIPPED"

    return {
        "is_valid": len(available) > 0,
        "validation_errors": errors,
        "processing_errors": [],
        "available_modalities": available,
        "missing_evidence": missing_evidence,
        "conflict_threshold": float(threshold),
        "transaction_result": None,
        "text_result": None,
        "communication_analysis": None,
        "spam_probability": None,
        "spam_risk_level": None,
        "financial_indicators": [],
        "masked_evidence_snippets": [],
        "communication_review_level": None,
        "communication_limitations": [],
        "escalation_reasons": [],
        "limitations": list(STANDARD_LIMITATIONS),
        "node_statuses": statuses,
    }


def route_after_validation(state: FairGuardState) -> str:
    if state.get("is_valid", False):
        return "transaction_risk"
    return "evidence_analysis"


# Node 2: Transaction Risk Agent
def transaction_risk_agent(state: FairGuardState) -> Dict[str, Any]:
    available = list(state.get("available_modalities", []))
    processing_errors = list(state.get("processing_errors", []))

    if "transaction" not in available:
        return {
            "transaction_result": None,
            "node_statuses": _update_node_status(state, "transaction_risk", "SKIPPED"),
        }

    try:
        artifact = get_transaction_artifact()
        raw_result = predict_transaction(state["transaction"], artifact)
        normalized_result = {
            "modality": "transaction",
            "score": raw_result["risk_probability"],
            "risk_level": raw_result["risk_level"],
        }
        return {
            "transaction_result": normalized_result,
            "node_statuses": _update_node_status(state, "transaction_risk", "EXECUTED"),
        }
    except Exception as exc:
        processing_errors.append(
            f"Transaction model analysis failed ({type(exc).__name__}): {exc}"
        )
        available = [m for m in available if m != "transaction"]
        return {
            "transaction_result": None,
            "available_modalities": available,
            "processing_errors": processing_errors,
            "node_statuses": _update_node_status(state, "transaction_risk", "ERROR"),
        }


# Node 3: Communication Risk Agent (uses communication_intelligence.py)
def communication_risk_agent(state: FairGuardState) -> Dict[str, Any]:
    available = list(state.get("available_modalities", []))
    processing_errors = list(state.get("processing_errors", []))
    validation_errors = list(state.get("validation_errors", []))

    if "text" not in available:
        return {
            "text_result": None,
            "communication_analysis": None,
            "spam_probability": None,
            "spam_risk_level": None,
            "financial_indicators": [],
            "masked_evidence_snippets": [],
            "communication_review_level": None,
            "communication_limitations": [],
            "node_statuses": _update_node_status(state, "communication_risk", "SKIPPED"),
        }

    # Load model first so failures are reported cleanly rather than swallowed
    text_model = None
    model_load_error: Optional[str] = None
    try:
        text_model = get_text_model()
    except Exception as exc:
        model_load_error = f"SMS spam model loading failed ({type(exc).__name__}): {exc}"
        processing_errors.append(model_load_error)

    try:
        analysis = analyze_communication(state["message"], model=text_model)
    except Exception as exc:
        processing_errors.append(
            f"Communication analysis failed ({type(exc).__name__}): {exc}"
        )
        available = [m for m in available if m != "text"]
        return {
            "text_result": None,
            "communication_analysis": None,
            "spam_probability": None,
            "spam_risk_level": None,
            "financial_indicators": [],
            "masked_evidence_snippets": [],
            "communication_review_level": "UNAVAILABLE_ERROR",
            "communication_limitations": [],
            "available_modalities": available,
            "processing_errors": processing_errors,
            "node_statuses": _update_node_status(state, "communication_risk", "ERROR"),
        }

    if not analysis.get("input_valid", False):
        validation_errors.append(
            "Communication input was rejected by communication_intelligence validation."
        )
        available = [m for m in available if m != "text"]
        return {
            "text_result": None,
            "communication_analysis": _sanitize_analysis_for_state(analysis),
            "spam_probability": None,
            "spam_risk_level": None,
            "financial_indicators": [],
            "masked_evidence_snippets": [],
            "communication_review_level": "INVALID_INPUT",
            "communication_limitations": list(analysis.get("limitations", [])),
            "available_modalities": available,
            "validation_errors": validation_errors,
            "processing_errors": processing_errors,
            "node_statuses": _update_node_status(state, "communication_risk", "SKIPPED"),
        }

    spam_prob = analysis.get("spam_probability")
    spam_level = analysis.get("spam_risk_level")
    indicators = list(analysis.get("detected_indicators", []))
    masked_snippets = list(analysis.get("evidence_snippets", []))
    comm_review_level = str(analysis.get("heuristic_review_level", "UNAVAILABLE_ERROR"))
    comm_limits = list(analysis.get("limitations", []))

    # Surface any internal ML inference failure explicitly (never mask as LOW risk)
    node_status = "EXECUTED"
    text_result: Optional[Dict[str, Any]] = None
    if spam_prob is None or spam_level is None:
        if model_load_error is None:
            processing_errors.append(
                "SMS spam model inference was unavailable; communication ML score could not be computed."
            )
        node_status = "ERROR"
    else:
        text_result = {
            "modality": "text",
            "score": float(spam_prob),
            "risk_level": str(spam_level),
            "label": "SMS spam probability (proxy)",
        }

    return {
        "text_result": text_result,
        "communication_analysis": _sanitize_analysis_for_state(analysis),
        "spam_probability": float(spam_prob) if spam_prob is not None else None,
        "spam_risk_level": str(spam_level) if spam_level is not None else None,
        "financial_indicators": indicators,
        "masked_evidence_snippets": masked_snippets,
        "communication_review_level": comm_review_level,
        "communication_limitations": comm_limits,
        "processing_errors": processing_errors,
        "node_statuses": _update_node_status(state, "communication_risk", node_status),
    }


def _sanitize_analysis_for_state(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Omit raw original_text from shared state copy to reduce exposure."""
    return {
        key: value
        for key, value in analysis.items()
        if key != "original_text"
    }


# Node 4: Evidence Analysis Agent
def evidence_analysis_agent(state: FairGuardState) -> Dict[str, Any]:
    tx_result = state.get("transaction_result")
    text_result = state.get("text_result")
    indicators = list(state.get("financial_indicators", []))
    comm_review_level = state.get("communication_review_level")
    processing_errors = list(state.get("processing_errors", []))
    threshold = state.get("conflict_threshold", DEFAULT_CONFLICT_THRESHOLD)

    available_models: List[str] = []
    if tx_result is not None:
        available_models.append("transaction")
    if text_result is not None:
        available_models.append("text")

    missing_evidence = [m for m in ("transaction", "text") if m not in available_models]
    escalation_reasons: List[str] = []
    score_difference: Optional[float] = None

    if processing_errors:
        for err in processing_errors:
            escalation_reasons.append(f"Processing error: {err}")

    if comm_review_level == "PRIORITY_HUMAN_REVIEW":
        readable = ", ".join(ind.replace("_", " ") for ind in indicators)
        escalation_reasons.append(
            f"High-priority financial exploitation indicator(s) detected: {readable}."
            if readable
            else "Communication intelligence layer recommended priority human review."
        )
    elif comm_review_level == "REVIEW_RECOMMENDED" and indicators:
        readable = ", ".join(ind.replace("_", " ") for ind in indicators)
        escalation_reasons.append(
            f"Financial exploitation indicator(s) detected: {readable}."
        )

    if len(available_models) == 2:
        score_difference = round(abs(tx_result["score"] - text_result["score"]), 4)
        if score_difference >= threshold:
            escalation_reasons.append(
                f"Heuristic score disagreement ({score_difference:.4f} >= {threshold:.2f}) "
                "between transaction fraud probability and SMS spam proxy probability."
            )

    if processing_errors:
        evidence_status = "PROCESSING_ERROR"
    elif len(available_models) == 0:
        evidence_status = "NO_VALID_EVIDENCE"
    elif len(available_models) == 1:
        evidence_status = "MISSING_MODALITY"
        missing_name = missing_evidence[0]
        escalation_reasons.append(
            f"Missing '{missing_name}' evidence; single-modality assessment is incomplete."
        )
    elif score_difference is not None and score_difference >= threshold:
        evidence_status = "CONFLICT"
    else:
        evidence_status = "CONSISTENT"

    if (
        tx_result is not None
        and text_result is not None
        and tx_result["risk_level"] == "HIGH"
        and text_result["risk_level"] == "HIGH"
    ):
        escalation_reasons.append(
            "Both transaction model probability and SMS spam proxy probability are HIGH."
        )

    if (
        tx_result is not None
        and text_result is not None
        and (
            (tx_result["risk_level"] == "MEDIUM" or text_result["risk_level"] == "MEDIUM")
            or (tx_result["risk_level"] != text_result["risk_level"] and evidence_status == "CONSISTENT")
        )
    ):
        escalation_reasons.append(
            f"Mixed or intermediate model risk categories (transaction={tx_result['risk_level']}, "
            f"spam proxy={text_result['risk_level']})."
        )

    # Deduplicate while preserving order
    unique_reasons = list(dict.fromkeys(escalation_reasons))

    return {
        "available_modalities": available_models,
        "missing_evidence": missing_evidence,
        "evidence_status": evidence_status,
        "score_difference": score_difference,
        "escalation_reasons": unique_reasons,
        "node_statuses": _update_node_status(state, "evidence_analysis", "EXECUTED"),
    }


# Node 5: Decision Agent
def decision_agent(state: FairGuardState) -> Dict[str, Any]:
    tx_result = state.get("transaction_result")
    text_result = state.get("text_result")
    evidence_status = state.get("evidence_status", "NO_VALID_EVIDENCE")
    score_diff = state.get("score_difference")
    threshold = state.get("conflict_threshold", DEFAULT_CONFLICT_THRESHOLD)
    validation_errors = state.get("validation_errors", [])
    processing_errors = state.get("processing_errors", [])
    indicators = state.get("financial_indicators", [])
    comm_review_level = state.get("communication_review_level")
    available = state.get("available_modalities", [])
    missing_evidence = state.get("missing_evidence", [])

    # 1. Explicit error state (never return a fake low-risk result on failure)
    if processing_errors:
        return {
            "decision": "ASSESSMENT_ERROR",
            "recommended_next_action": (
                "Inspect system/model error details and re-run assessment; do not "
                "treat this case as low risk."
            ),
            "reasoning": (
                "One or more model or communication-analysis errors prevented a complete "
                f"assessment: {'; '.join(processing_errors)}. The system explicitly flags "
                "ASSESSMENT_ERROR rather than defaulting to a low-risk outcome."
            ),
            "node_statuses": _update_node_status(state, "decision", "EXECUTED"),
        }

    # 2. Invalid or empty inputs
    if evidence_status == "NO_VALID_EVIDENCE":
        error_text = "; ".join(validation_errors) if validation_errors else "No valid modality data provided."
        return {
            "decision": "INVALID_INPUT",
            "recommended_next_action": (
                "Provide at least one valid transaction dictionary or non-empty communication message."
            ),
            "reasoning": (
                "Cannot assess risk because no valid evidence modality was provided. "
                f"Details: {error_text}"
            ),
            "node_statuses": _update_node_status(state, "decision", "EXECUTED"),
        }

    # 3. Rule-based high-priority financial indicators override low model scores
    if comm_review_level == "PRIORITY_HUMAN_REVIEW":
        readable = ", ".join(ind.replace("_", " ") for ind in indicators) or "rule-based risk signals"
        return {
            "decision": "PRIORITY_HUMAN_REVIEW",
            "recommended_next_action": (
                "Assign to a human analyst for priority review: verify transaction legitimacy, "
                "contact the customer through an independent official channel, and inspect masked "
                "communication indicators. Do not automatically block payments."
            ),
            "reasoning": (
                f"Priority human review triggered by rule-based financial exploitation "
                f"indicator(s) ({readable}), which override low automated model scores when present. "
                "Note: heuristic indicators justify investigation and do not establish confirmed fraud."
            ),
            "node_statuses": _update_node_status(state, "decision", "EXECUTED"),
        }

    # 4. Heuristic disagreement between transaction probability and SMS spam proxy
    if evidence_status == "CONFLICT":
        return {
            "decision": "EVIDENCE_CONFLICT_REVIEW",
            "recommended_next_action": (
                "Route to a human reviewer to examine why transaction risk and SMS spam proxy "
                "signals disagree, and gather independent context before deciding."
            ),
            "reasoning": (
                f"Score disagreement detected between transaction fraud model "
                f"({tx_result['score']:.2%}, {tx_result['risk_level']}) and SMS spam proxy model "
                f"({text_result['score']:.2%}, {text_result['risk_level']}); difference "
                f"({score_diff:.4f}) meets/exceeds the manually chosen heuristic threshold "
                f"({threshold:.2f}). Because the two models estimate different targets, disagreement "
                "requires human review rather than automated certainty."
            ),
            "node_statuses": _update_node_status(state, "decision", "EXECUTED"),
        }

    # 5. Missing modality (single input)
    if evidence_status == "MISSING_MODALITY":
        only_mod = available[0]
        missing_mod = missing_evidence[0] if missing_evidence else "other modality"
        only_res = tx_result if only_mod == "transaction" else text_result
        only_label = (
            "transaction model probability"
            if only_mod == "transaction"
            else "SMS spam proxy probability"
        )
        return {
            "decision": "INCOMPLETE_EVIDENCE_REVIEW",
            "recommended_next_action": (
                f"Obtain missing '{missing_mod}' evidence if available and perform a cautious "
                "human review before making any operational decision."
            ),
            "reasoning": (
                f"Only '{only_mod}' evidence is available ({only_label}: {only_res['score']:.2%}, "
                f"{only_res['risk_level']}); '{missing_mod}' evidence is missing. Routed to "
                "INCOMPLETE_EVIDENCE_REVIEW rather than claiming certainty from a single signal."
            ),
            "node_statuses": _update_node_status(state, "decision", "EXECUTED"),
        }

    # 6. Both models present and within heuristic conflict threshold
    tx_level = tx_result["risk_level"]
    text_level = text_result["risk_level"]

    if tx_level == "HIGH" and text_level == "HIGH":
        return {
            "decision": "ELEVATED_RISK_SUPPORT",
            "recommended_next_action": (
                "Escalate for timely human investigation: corroborate transaction details, "
                "sender context, and communication history. Do not issue an automated fraud verdict."
            ),
            "reasoning": (
                f"Both models report elevated signals within the {threshold:.2f} heuristic gap: "
                f"transaction fraud model ({tx_result['score']:.2%}, HIGH) and SMS spam proxy "
                f"({text_result['score']:.2%}, HIGH), difference {score_diff:.4f}. Flagged as "
                "ELEVATED_RISK_SUPPORT for human investigation — not confirmed fraud."
            ),
            "node_statuses": _update_node_status(state, "decision", "EXECUTED"),
        }

    if (
        tx_level == "LOW"
        and text_level == "LOW"
        and comm_review_level == "NO_OBVIOUS_INDICATOR"
    ):
        return {
            "decision": "LOW_RISK_SUPPORT",
            "recommended_next_action": (
                "No escalation triggered by current automated signals; continue standard "
                "monitoring because low scores cannot guarantee absence of exploitation."
            ),
            "reasoning": (
                f"Transaction fraud model ({tx_result['score']:.2%}, LOW) and SMS spam proxy "
                f"({text_result['score']:.2%}, LOW) are both low (difference {score_diff:.4f} "
                f"< {threshold:.2f}), and rule-based analysis detected no obvious financial "
                "exploitation indicators. Lower-risk decision support only — not proof of safety."
            ),
            "node_statuses": _update_node_status(state, "decision", "EXECUTED"),
        }

    # 7. Conservative fallback for intermediate/mixed models or single non-priority indicator
    ind_note = (
        f"; rule-based indicators detected: {', '.join(i.replace('_', ' ') for i in indicators)}"
        if indicators
        else ""
    )
    return {
        "decision": "INCOMPLETE_EVIDENCE_REVIEW",
        "recommended_next_action": (
            "Conduct cautious human review of both the transaction details and communication "
            "context before taking any action."
        ),
        "reasoning": (
            f"Intermediate or mixed signals observed: transaction fraud model "
            f"({tx_result['score']:.2%}, {tx_level}) and SMS spam proxy "
            f"({text_result['score']:.2%}, {text_level}), difference {score_diff:.4f}{ind_note}. "
            "Routed conservatively for human review."
        ),
        "node_statuses": _update_node_status(state, "decision", "EXECUTED"),
    }


# Node 6: Final Response Builder (explainable & privacy-safe)
def final_response_agent(state: FairGuardState) -> Dict[str, Any]:
    statuses = _update_node_status(state, "final_response", "EXECUTED")
    combined_limitations = list(STANDARD_LIMITATIONS)
    for item in state.get("communication_limitations", []):
        if item not in combined_limitations:
            combined_limitations.append(item)

    response = {
        "available_modalities": state.get("available_modalities", []),
        "missing_evidence": state.get("missing_evidence", []),
        "transaction_result": state.get("transaction_result"),
        "text_result": state.get("text_result"),
        "communication_analysis": state.get("communication_analysis"),
        "spam_probability": state.get("spam_probability"),
        "spam_risk_level": state.get("spam_risk_level"),
        "financial_indicators": state.get("financial_indicators", []),
        "masked_evidence_snippets": state.get("masked_evidence_snippets", []),
        "communication_review_level": state.get("communication_review_level"),
        "communication_limitations": state.get("communication_limitations", []),
        "evidence_status": state.get("evidence_status", "NO_VALID_EVIDENCE"),
        "score_difference": state.get("score_difference"),
        "escalation_reasons": state.get("escalation_reasons", []),
        "processing_errors": state.get("processing_errors", []),
        "decision": state.get("decision", "INVALID_INPUT"),
        "reasoning": state.get("reasoning", ""),
        "recommended_next_action": state.get("recommended_next_action", ""),
        "limitations": combined_limitations,
        "node_statuses": statuses,
    }
    return {"final_response": response, "node_statuses": statuses}


def build_graph():
    workflow = StateGraph(FairGuardState)

    workflow.add_node("input_validation", input_validation_agent)
    workflow.add_node("transaction_risk", transaction_risk_agent)
    workflow.add_node("communication_risk", communication_risk_agent)
    workflow.add_node("evidence_analysis", evidence_analysis_agent)
    workflow.add_node("decision", decision_agent)
    workflow.add_node("final_response", final_response_agent)

    workflow.add_edge(START, "input_validation")
    workflow.add_conditional_edges(
        "input_validation",
        route_after_validation,
        {
            "transaction_risk": "transaction_risk",
            "evidence_analysis": "evidence_analysis",
        },
    )
    workflow.add_edge("transaction_risk", "communication_risk")
    workflow.add_edge("communication_risk", "evidence_analysis")
    workflow.add_edge("evidence_analysis", "decision")
    workflow.add_edge("decision", "final_response")
    workflow.add_edge("final_response", END)

    return workflow.compile()


def analyze_case(
    transaction: Optional[Dict[str, Any]] = None,
    message: Optional[str] = None,
    conflict_threshold: float = DEFAULT_CONFLICT_THRESHOLD,
    graph=None,
) -> Dict[str, Any]:
    if graph is None:
        graph = build_graph()

    initial_state: FairGuardState = {
        "transaction": transaction,
        "message": message,
        "conflict_threshold": conflict_threshold,
    }
    result_state = graph.invoke(initial_state)
    return result_state["final_response"]


# Synthetic demonstration cases (not paired real-world records or evaluation data)
DEMO_CASES: List[Dict[str, Any]] = [
    {
        "name": "1. Normal transaction + normal communication",
        "transaction": {
            "type": "PAYMENT",
            "amount": 500,
            "oldbalanceOrg": 10000,
            "newbalanceOrig": 9500,
            "oldbalanceDest": 0,
            "newbalanceDest": 0,
        },
        "message": "Your monthly statement for April is ready in your online portal.",
    },
    {
        "name": "2. Suspicious transaction + suspicious communication",
        "transaction": {
            "type": "TRANSFER",
            "amount": 150000,
            "oldbalanceOrg": 150000,
            "newbalanceOrig": 0,
            "oldbalanceDest": 0,
            "newbalanceDest": 0,
        },
        "message": "Congratulations! You won a FREE cash prize. Click this link to claim now: https://bit.ly/claim-prize-99",
    },
    {
        "name": "3. High transaction risk + low spam communication",
        "transaction": {
            "type": "TRANSFER",
            "amount": 150000,
            "oldbalanceOrg": 150000,
            "newbalanceOrig": 0,
            "oldbalanceDest": 0,
            "newbalanceDest": 0,
        },
        "message": "Hi, are we still meeting at the library at 4 PM tomorrow?",
    },
    {
        "name": "4. Low transaction risk + coercive money transfer message",
        "transaction": {
            "type": "PAYMENT",
            "amount": 500,
            "oldbalanceOrg": 10000,
            "newbalanceOrig": 9500,
            "oldbalanceDest": 0,
            "newbalanceDest": 0,
        },
        "message": "This is from the cyber cell department. An arrest warrant will be issued unless you transfer Rs. 25,000 immediately. Do not tell anyone about this.",
    },
    {
        "name": "5. Transaction only",
        "transaction": {
            "type": "CASH_OUT",
            "amount": 200000,
            "oldbalanceOrg": 200000,
            "newbalanceOrig": 0,
            "oldbalanceDest": 0,
            "newbalanceDest": 200000,
        },
        "message": None,
    },
    {
        "name": "6. Communication only",
        "transaction": None,
        "message": "URGENT: Your bank account will be suspended within 2 hours. Visit http://192.168.1.50/verify-kyc right now.",
    },
    {
        "name": "7. OTP solicitation (low/medium spam probability)",
        "transaction": {
            "type": "PAYMENT",
            "amount": 500,
            "oldbalanceOrg": 10000,
            "newbalanceOrig": 9500,
            "oldbalanceDest": 0,
            "newbalanceDest": 0,
        },
        "message": "Dear customer, please share your OTP 482910 immediately to verify your bank login.",
    },
    {
        "name": "8. Fake lottery with suspicious URL",
        "transaction": {
            "type": "PAYMENT",
            "amount": 500,
            "oldbalanceOrg": 10000,
            "newbalanceOrig": 9500,
            "oldbalanceDest": 0,
            "newbalanceDest": 0,
        },
        "message": "Congratulations! You won a cash prize of Rs. 50,000 in our lucky draw lottery. Click this link to claim now: https://bit.ly/claim-prize-99",
    },
    {
        "name": "9. Harmless educational phishing message",
        "transaction": {
            "type": "PAYMENT",
            "amount": 500,
            "oldbalanceOrg": 10000,
            "newbalanceOrig": 9500,
            "oldbalanceDest": 0,
            "newbalanceDest": 0,
        },
        "message": "Educational tip: Never share your OTP or click suspicious links claiming your bank account will be blocked. Report phishing messages to your bank.",
    },
    {
        "name": "10. Invalid input",
        "transaction": None,
        "message": None,
    },
]


if __name__ == "__main__":
    import json

    compiled_graph = build_graph()
    print("FAIRGUARD AI - PHASE 7 AGENTIC MULTIMODAL ORCHESTRATION")
    print("=" * 68)
    print("Constructed demonstration cases — not paired real-world records or evaluation data.")

    for case in DEMO_CASES:
        output = analyze_case(
            transaction=case["transaction"],
            message=case["message"],
            graph=compiled_graph,
        )
        print(f"\n--- {case['name']} ---")
        print(json.dumps(output, indent=2))
