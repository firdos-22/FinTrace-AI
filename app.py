"""FairGuard AI — academic multimodal decision-support dashboard."""

import html
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st

from agent_graph import (
    DEFAULT_CONFLICT_THRESHOLD,
    analyze_case,
    build_graph,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

TEXT_MODEL_PATH = MODELS_DIR / "text_risk_model.joblib"
TRANSACTION_MODEL_PATH = MODELS_DIR / "transaction_risk_model.joblib"

TEXT_METRICS_PATH = REPORTS_DIR / "text_metrics.json"
TRANSACTION_METRICS_PATH = REPORTS_DIR / "transaction_metrics.json"

TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]


# ============================================================
# 2. DEMONSTRATION SCENARIOS
# ============================================================

def tx(
    kind="PAYMENT",
    amount=500.0,
    old=10000.0,
    new=9500.0,
    dest_old=0.0,
    dest_new=0.0,
):
    return {
        "type": kind,
        "amount": amount,
        "oldbalanceOrg": old,
        "newbalanceOrig": new,
        "oldbalanceDest": dest_old,
        "newbalanceDest": dest_new,
    }


NORMAL = tx()

HIGH = tx(
    kind="TRANSFER",
    amount=150000.0,
    old=150000.0,
    new=0.0,
)


DEMO_SCENARIOS = {
    "1. Normal Both": (
        "Normal transaction and normal communication",
        NORMAL,
        "Your monthly statement for April is ready in your online portal.",
    ),

    "2. Suspicious Both": (
        "Suspicious transaction and suspicious communication",
        HIGH,
        "Congratulations! You won a FREE cash prize. "
        "Click this link to claim now: https://bit.ly/claim-prize-99",
    ),

    "3. High Tx / Low Spam": (
        "High transaction risk and low spam communication",
        HIGH,
        "Hi, are we still meeting at the library at 4 PM tomorrow?",
    ),

    "4. Low Tx / Coercive": (
        "Low transaction risk with coercive financial communication",
        NORMAL,
        "This is from the cyber cell department. "
        "An arrest warrant will be issued unless you transfer "
        "Rs. 25,000 immediately. Do not tell anyone about this.",
    ),

    "5. Transaction Only": (
        "Transaction evidence only",
        tx(
            "CASH_OUT",
            200000.0,
            200000.0,
            0.0,
            0.0,
            200000.0,
        ),
        None,
    ),

    "6. Comm Only": (
        "Communication evidence only",
        None,
        "URGENT: Your bank account will be suspended within "
        "2 hours. Visit http://192.168.1.50/verify-kyc right now.",
    ),

    "7. OTP Solicitation": (
        "OTP solicitation",
        NORMAL,
        "Dear customer, please share your OTP 482910 "
        "immediately to verify your bank login.",
    ),

    "8. Fake Lottery URL": (
        "Fake lottery with suspicious URL",
        NORMAL,
        "Congratulations! You won a cash prize of Rs. 50,000 "
        "in our lucky draw lottery. Click this link to claim "
        "now: https://bit.ly/claim-prize-99",
    ),

    "9. Educational Tip": (
        "Harmless educational phishing message",
        NORMAL,
        "Educational tip: Never share your OTP or click "
        "suspicious links claiming your bank account will "
        "be blocked. Report phishing messages to your bank.",
    ),

    "10. Invalid Input": (
        "Invalid input without enabled modalities",
        None,
        None,
    ),
}


# ============================================================
# 3. DECISION CONFIGURATION
# ============================================================

DECISIONS = {
    "LOW_RISK_SUPPORT": (
        "Low-risk decision support",
        "Low model scores and no obvious exploitation indicators. "
        "This is not proof of safety.",
        "#4ade80",
    ),

    "ELEVATED_RISK_SUPPORT": (
        "Elevated-risk support",
        "Elevated signals support human investigation. "
        "This is not confirmed fraud.",
        "#f87171",
    ),

    "PRIORITY_HUMAN_REVIEW": (
        "Priority human review",
        "Priority financial exploitation indicators detected. "
        "No automatic payment blocking is performed.",
        "#f87171",
    ),

    "EVIDENCE_CONFLICT_REVIEW": (
        "Evidence conflict review",
        "Transaction and SMS proxy scores disagree beyond "
        "the heuristic conflict threshold.",
        "#fbbf24",
    ),

    "INCOMPLETE_EVIDENCE_REVIEW": (
        "Incomplete or cautious review",
        "Missing evidence, mixed signals, or individual "
        "indicators require additional review.",
        "#fbbf24",
    ),

    "ASSESSMENT_ERROR": (
        "Model or processing error",
        "Do not treat an incomplete assessment as low risk.",
        "#f87171",
    ),

    "INVALID_INPUT": (
        "Invalid input",
        "No valid modality data was available to evaluate.",
        "#94a3b8",
    ),

    "LOW_RISK": (
        "Low risk (legacy)",
        "Low signals are not a guarantee of safety.",
        "#4ade80",
    ),

    "HIGH_RISK_ALERT": (
        "High-risk alert (legacy)",
        "Escalate for investigation, not confirmed fraud.",
        "#f87171",
    ),

    "HUMAN_REVIEW": (
        "Human review (legacy)",
        "Human review is required.",
        "#fbbf24",
    ),
}


COLORS = {
    "LOW": "#4ade80",
    "MEDIUM": "#fbbf24",
    "HIGH": "#f87171",
}


SAFE_JSON_KEYS = (
    "decision",
    "evidence_status",
    "available_modalities",
    "missing_evidence",
    "score_difference",
    "communication_review_level",
    "financial_indicators",
    "node_statuses",
)


# ============================================================
# 4. PROFESSIONAL DASHBOARD STYLING
# ============================================================

CSS = """
<style>

/* =========================================================
   FAIRGUARD AI — PROFESSIONAL DARK DASHBOARD
   ========================================================= */

/* Main application */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #0b1120 !important;
    color: #f1f5f9 !important;
}

/* Main content width */
[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1250px !important;
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebarContent"] {
    background-color: #101827 !important;
    color: #f1f5f9 !important;
    border-right: 1px solid #263449;
}

/* Header */
[data-testid="stHeader"] {
    background-color: #0b1120 !important;
}

/* Standard text */
.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    color: #f1f5f9 !important;
}

/* Secondary text */
[data-testid="stCaptionContainer"] p,
.stCaption {
    color: #aabbd0 !important;
}

/* Sidebar navigation text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #e2e8f0 !important;
}

/* =========================================================
   BUTTONS
   ========================================================= */

.stButton > button {
    background-color: #1e293b !important;
    color: #e2e8f0 !important;
    border: 1px solid #40536d !important;
    border-radius: 8px !important;
    min-height: 46px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    white-space: normal !important;
    line-height: 1.3 !important;
    transition: all 0.2s ease;
}

/* Button text */
.stButton > button p,
.stButton > button span {
    color: #e2e8f0 !important;
}

/* Hover effect */
.stButton > button:hover {
    background-color: #153c55 !important;
    border-color: #22d3ee !important;
    color: #67e8f9 !important;
}

/* Primary analyze button */
.stButton > button[kind="primary"] {
    background-color: #0891b2 !important;
    color: #ffffff !important;
    border: none !important;
    min-height: 52px !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
}

.stButton > button[kind="primary"] p {
    color: #ffffff !important;
}

.stButton > button[kind="primary"]:hover {
    background-color: #06b6d4 !important;
}

/* =========================================================
   INPUT FIELDS
   ========================================================= */

.stTextArea textarea,
.stTextInput input,
.stNumberInput input {
    background-color: #111d30 !important;
    color: #f8fafc !important;
    border: 1px solid #40536d !important;
    border-radius: 7px !important;
}

/* Dropdown */
[data-baseweb="select"] > div {
    background-color: #111d30 !important;
    color: #f8fafc !important;
    border-color: #40536d !important;
}

[data-baseweb="select"] span {
    color: #f8fafc !important;
}

/* Dropdown menu */
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"] {
    background-color: #1e293b !important;
    color: #f8fafc !important;
}

/* Input placeholders */
textarea::placeholder,
input::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}

/* =========================================================
   STREAMLIT CONTAINERS
   ========================================================= */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #131e30 !important;
    border: 1px solid #34445c !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}

/* Divider */
hr {
    border-color: #334155 !important;
}

/* =========================================================
   HERO SECTION
   ========================================================= */

.fg-hero {
    background: linear-gradient(
        120deg,
        #142338,
        #102c42
    );
    border: 1px solid #2c5268;
    border-left: 5px solid #22d3ee;
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
}

.fg-eyebrow {
    color: #22d3ee !important;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

.fg-title {
    color: #f8fafc !important;
    font-size: 1.9rem;
    font-weight: 750;
    line-height: 1.25;
    margin-bottom: 0.65rem;
}

.fg-desc {
    color: #b9cce0 !important;
    font-size: 0.95rem;
    line-height: 1.65;
}

/* =========================================================
   RESULT CARDS
   ========================================================= */

.fg-card {
    background-color: #152338;
    border: 1px solid #344b64;
    border-radius: 12px;
    padding: 1.15rem;
    margin-bottom: 0.8rem;
    color: #e2e8f0 !important;
    overflow-wrap: anywhere;
}

.fg-label {
    color: #a5b8ce !important;
    font-size: 0.75rem;
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 0.5rem;
}

.fg-value {
    color: #f8fafc;
    font-size: 1.7rem;
    font-weight: 750;
    margin: 0.3rem 0;
    overflow-wrap: anywhere;
}

.fg-banner {
    background-color: #152338;
    border-radius: 12px;
    padding: 1.35rem;
    margin-bottom: 1rem;
}

/* Indicator badges */
.fg-badge {
    display: inline-block;
    background-color: #352b18;
    color: #fcd34d !important;
    border: 1px solid #926b25;
    border-radius: 20px;
    padding: 0.3rem 0.65rem;
    margin: 0.2rem;
    font-size: 0.75rem;
    font-weight: 600;
}

/* =========================================================
   AGENT WORKFLOW
   ========================================================= */

.fg-node {
    background-color: #152338;
    color: #cbd5e1 !important;
    border: 1px solid #344b64;
    border-left: 4px solid #22d3ee;
    border-radius: 10px;
    padding: 1rem;
    margin: 0.4rem 0;
}

.fg-node b {
    color: #f8fafc !important;
}

.fg-node small {
    color: #22d3ee !important;
}

.fg-arrow {
    text-align: center;
    color: #22d3ee !important;
    font-size: 1.1rem;
    margin: 0.25rem 0;
}

/* =========================================================
   RESPONSIVE SCREEN
   ========================================================= */

@media (max-width: 1000px) {

    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    .fg-title {
        font-size: 1.45rem;
    }

    .fg-value {
        font-size: 1.3rem;
    }

    .stButton > button {
        font-size: 0.75rem !important;
        min-height: 48px !important;
    }
}
/* FINAL BUTTON CONTRAST FIX */

[data-testid="stBaseButton-secondary"] {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #475569 !important;
    border-radius: 8px !important;
    min-height: 46px !important;
    font-weight: 600 !important;
}

[data-testid="stBaseButton-secondary"] p,
[data-testid="stBaseButton-secondary"] span,
[data-testid="stBaseButton-secondary"] div {
    color: #f8fafc !important;
    background: transparent !important;
}

[data-testid="stBaseButton-secondary"]:hover {
    background-color: #164e63 !important;
    border: 1px solid #22d3ee !important;
    color: #ffffff !important;
}

[data-testid="stBaseButton-primary"] {
    background-color: #0891b2 !important;
    color: #ffffff !important;
    border: none !important;
    font-weight: 700 !important;
    min-height: 52px !important;
}

[data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primary"] span {
    color: #ffffff !important;
}

/* Improve content proportions */

[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1150px !important;
}

/* Improve dropdown visibility */

[data-baseweb="select"] > div {
    background-color: #1e293b !important;
    border: 1px solid #475569 !important;
    color: #f8fafc !important;
}

[data-baseweb="select"] span,
[data-baseweb="select"] input {
    color: #f8fafc !important;
}

/* Improve demonstration button spacing */

[data-testid="stHorizontalBlock"] {
    gap: 0.75rem;
}

</style>
"""


# ============================================================
# 5. REUSABLE DASHBOARD COMPONENTS
# ============================================================

def esc(value: Any) -> str:
    """Escape dynamic content before rendering HTML."""
    return html.escape(str(value))


def configure_page():
    st.set_page_config(
        page_title="FairGuard AI",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(CSS, unsafe_allow_html=True)


def render_hero(eyebrow, title, description):
    st.markdown(
        f"""
        <div class="fg-hero">
            <div class="fg-eyebrow">{esc(eyebrow)}</div>
            <div class="fg-title">{esc(title)}</div>
            <div class="fg-desc">{esc(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card(title, body):
    st.markdown(
        f"""
        <div class="fg-card">
            <div class="fg-label">{esc(title)}</div>
            <div>{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_list(values):
    if not values:
        return "None"

    if not isinstance(values, (list, tuple)):
        return str(values)

    return ", ".join(str(value) for value in values)


def format_score(value):
    try:
        number = float(value)

        if not math.isfinite(number):
            return "N/A"

        return f"{number:.4f}"

    except (TypeError, ValueError):
        return "N/A"


# ============================================================
# 6. MODEL AND REPORT LOADING
# ============================================================

@st.cache_resource
def get_compiled_workflow():
    """Compile the LangGraph workflow once per Streamlit session."""
    return build_graph()


@st.cache_data
def load_json_report(
    path_str: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:

    path = Path(path_str)

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            return None, f"Unexpected JSON format: {path.name}"

        return data, None

    except FileNotFoundError:
        return None, f"Metrics file not found: {path.name}"

    except (OSError, ValueError):
        return None, f"Unable to read {path.name}."


# ============================================================
# 7. SESSION STATE MANAGEMENT
# ============================================================

def init_session_state():

    defaults = {
        "use_transaction": True,
        "tx_type": "PAYMENT",
        "tx_amount": 500.0,
        "tx_old_org": 10000.0,
        "tx_new_org": 9500.0,
        "tx_old_dest": 0.0,
        "tx_new_dest": 0.0,
        "use_message": True,
        "msg_text": (
            "Hi, are we still meeting at the library "
            "at 4 PM tomorrow?"
        ),
        "active_scenario": None,
        "last_result": None,
        "last_error": None,
        "last_shap_transaction": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_scenario(key):

    label, transaction, message = DEMO_SCENARIOS[key]

    st.session_state["use_transaction"] = (
        transaction is not None
    )

    if transaction is not None:

        mapping = {
            "type": "tx_type",
            "amount": "tx_amount",
            "oldbalanceOrg": "tx_old_org",
            "newbalanceOrig": "tx_new_org",
            "oldbalanceDest": "tx_old_dest",
            "newbalanceDest": "tx_new_dest",
        }

        for field, state_key in mapping.items():
            st.session_state[state_key] = transaction[field]

    st.session_state["use_message"] = message is not None
    st.session_state["msg_text"] = message or ""
    st.session_state["active_scenario"] = label
    st.session_state["last_result"] = None
    st.session_state["last_error"] = None
    st.session_state["last_shap_transaction"] = None


# ============================================================
# 8. SIDEBAR NAVIGATION
# ============================================================

def render_sidebar():

    with st.sidebar:

        st.title("🛡️ FairGuard AI")

        st.caption("Multimodal Risk Intelligence")

        st.write(
            "Agentic financial exploitation decision support "
            "with explainable human-review recommendations."
        )

        page = st.radio(
            "Navigation",
            [
                "Risk Assessment",
                "Agent Workflow",
                "Model Performance",
                "Research Evaluation",
                "About Project",
            ],
        )

        st.divider()

        st.write("**System Artifacts**")

        artifacts = [
            ("Transaction model", TRANSACTION_MODEL_PATH),
            ("Text risk model", TEXT_MODEL_PATH),
            ("Transaction metrics", TRANSACTION_METRICS_PATH),
            ("Text metrics", TEXT_METRICS_PATH),
        ]

        for label, path in artifacts:

            status = "Found" if path.exists() else "Missing"

            st.caption(f"{status} · {label}")

        st.divider()

        st.caption(
            f"Conflict threshold: "
            f"{DEFAULT_CONFLICT_THRESHOLD:.2f} (heuristic)"
        )

        st.caption("Academic prototype — risk indicators only.")

    return page


# ============================================================
# 9. MODALITY SCORE CARDS
# ============================================================

def render_modality_card(title, result, fallback):

    if not isinstance(result, dict):

        render_card(title, esc(fallback))
        return

    try:

        score = float(result["score"])

        if not math.isfinite(score):
            raise ValueError

        if not 0 <= score <= 1:
            raise ValueError

    except (KeyError, TypeError, ValueError):

        render_card(
            title,
            "Score unavailable or invalid.",
        )

        return

    level = str(result.get("risk_level", "N/A"))

    color = COLORS.get(level.upper(), "#cbd5e1")

    render_card(
        title,
        f"""
        <div class="fg-value">{score:.2%}</div>
        <span style="color:{color}">
            Risk level: {esc(level)}
        </span>
        """,
    )


# ============================================================
# 10. PRIVACY-RESTRICTED JSON OUTPUT
# ============================================================

def safe_json(result):

    """
    Return an allowlisted response.

    Raw transaction inputs, original messages,
    masked snippets and internal error details
    are excluded from this JSON view.
    """

    output = {
        key: result.get(key)
        for key in SAFE_JSON_KEYS
    }

    for key in (
        "financial_indicators",
        "available_modalities",
        "missing_evidence",
    ):

        value = output.get(key)

        if isinstance(value, (list, tuple)):

            output[key] = [
                str(item) for item in value
            ]

        else:

            output[key] = []

    if not isinstance(output.get("node_statuses"), dict):

        output["node_statuses"] = {}

    return output


# ============================================================
# 11. DEMONSTRATION SCENARIO BUTTONS
# ============================================================

def render_demo_scenarios():

    st.markdown("#### Demonstration Scenarios")

    st.caption(
        "Constructed demonstrations, not paired real-world "
        "records or evaluation data. Load a scenario and "
        "click Analyze."
    )

    items = list(DEMO_SCENARIOS.items())

    for start in (0, 5):

        columns = st.columns(5)

        for column, item in zip(
            columns,
            items[start:start + 5],
        ):

            key, scenario = item

            label, _, _ = scenario

            with column:

                st.button(
                    key,
                    key=f"demo_{key}",
                    help=label,
                    on_click=apply_scenario,
                    args=(key,),
                    use_container_width=True,
                )

    if st.session_state.active_scenario:

        st.info(
            f"Loaded scenario: "
            f"{st.session_state.active_scenario}. "
            "Review the inputs and click Analyze."
        )


# ============================================================
# 12. EVIDENCE INPUT INTERFACE
# ============================================================

def render_evidence_inputs():

    st.markdown("#### Evidence Inputs")

    left, right = st.columns(2, gap="large")

    with left:

        with st.container(border=True):

            st.markdown("**A. Transaction Evidence**")

            use_transaction = st.toggle(
                "Include transaction evidence",
                key="use_transaction",
            )

            transaction_type = st.selectbox(
                "Transaction type",
                TRANSACTION_TYPES,
                key="tx_type",
                disabled=not use_transaction,
            )

            first, second = st.columns(2)

            with first:

                amount = st.number_input(
                    "Amount",
                    min_value=0.0,
                    step=100.0,
                    format="%.2f",
                    key="tx_amount",
                    disabled=not use_transaction,
                )

                old_origin = st.number_input(
                    "Origin old balance",
                    min_value=0.0,
                    step=100.0,
                    format="%.2f",
                    key="tx_old_org",
                    disabled=not use_transaction,
                )

                new_origin = st.number_input(
                    "Origin new balance",
                    min_value=0.0,
                    step=100.0,
                    format="%.2f",
                    key="tx_new_org",
                    disabled=not use_transaction,
                )

            with second:

                old_destination = st.number_input(
                    "Destination old balance",
                    min_value=0.0,
                    step=100.0,
                    format="%.2f",
                    key="tx_old_dest",
                    disabled=not use_transaction,
                )

                new_destination = st.number_input(
                    "Destination new balance",
                    min_value=0.0,
                    step=100.0,
                    format="%.2f",
                    key="tx_new_dest",
                    disabled=not use_transaction,
                )

    with right:

        with st.container(border=True):

            st.markdown("**B. Communication Evidence**")

            use_message = st.toggle(
                "Include communication evidence",
                key="use_message",
            )

            message = st.text_area(
                "SMS / communication message",
                key="msg_text",
                height=228,
                placeholder=(
                    "Enter a suspicious or benign "
                    "SMS message..."
                ),
                disabled=not use_message,
            )

            st.caption(
                "SMS spam probability is a proxy for "
                "suspicious communication and may "
                "underestimate phishing."
            )

    transaction = None

    if use_transaction:

        transaction = tx(
            transaction_type,
            amount,
            old_origin,
            new_origin,
            old_destination,
            new_destination,
        )

    if not use_message:

        message = None

    return transaction, message


# ============================================================
# 13. LANGGRAPH ASSESSMENT EXECUTION
# ============================================================

def execute_assessment(transaction, message):

    st.session_state.last_error = None
    st.session_state.last_result = None
    st.session_state.last_shap_transaction = None

    try:

        with st.spinner(
            "Running FairGuard AI LangGraph workflow..."
        ):

            result = analyze_case(
                transaction=transaction,
                message=message,
                conflict_threshold=DEFAULT_CONFLICT_THRESHOLD,
                graph=get_compiled_workflow(),
            )

        if not isinstance(result, dict):

            st.session_state.last_error = (
                "The workflow did not return a valid "
                "assessment. Human review is required."
            )

            return

        st.session_state.last_result = result

        if isinstance(transaction, dict):

            st.session_state.last_shap_transaction = (
                transaction.copy()
            )

    except FileNotFoundError:

        st.session_state.last_error = (
            "Required model files could not be found "
            "in the models/ directory."
        )

    except Exception:

        st.session_state.last_error = (
            "The assessment encountered an unexpected "
            "error. Do not treat this as low risk. "
            "Human review is required."
        )


# ============================================================
# 14. FINANCIAL INDICATORS
# ============================================================

def render_financial_indicators(result):

    indicators = result.get("financial_indicators") or []

    review_level = (
        result.get("communication_review_level") or "N/A"
    )

    with st.container(border=True):

        st.markdown(
            "**3. Financial Exploitation Indicators**"
        )

        st.caption(
            "Rule-based review signals, not learned "
            "confidence scores."
        )

        st.write(
            f"Review level: {review_level} · "
            f"{len(indicators)} indicator(s)"
        )

        if indicators:

            badges = []

            for indicator in indicators:

                label = str(indicator).replace("_", " ")

                badges.append(
                    f'<span class="fg-badge">'
                    f'{esc(label)}</span>'
                )

            st.markdown(
                " ".join(badges),
                unsafe_allow_html=True,
            )

        else:

            st.caption(
                "No obvious rule-based indicators matched."
            )


# ============================================================
# 15. MASKED EVIDENCE DISPLAY
# ============================================================

def render_masked_evidence(result):

    snippets = (
        result.get("masked_evidence_snippets") or []
    )

    with st.container(border=True):

        st.markdown("**4. Masked Evidence Snippets**")

        st.caption(
            "OTPs, emails, phone numbers and URLs "
            "are intended to be redacted."
        )

        if not snippets:

            st.caption("No masked snippets available.")
            return

        for item in snippets:

            if not isinstance(item, dict):
                continue

            indicator = str(
                item.get("indicator", "indicator")
            ).replace("_", " ")

            snippet = str(item.get("snippet", ""))

            st.write(f"**{indicator}**")

            # Use code rendering rather than HTML or Markdown
            # for message-derived content.
            st.code(snippet, language=None)


# ============================================================
# 16. MULTIMODAL EVIDENCE ANALYSIS
# ============================================================

def render_evidence_analysis(result):

    with st.container(border=True):

        st.markdown(
            "**5. Multimodal Evidence Analysis**"
        )

        first, second, third = st.columns(3)

        difference = format_score(
            result.get("score_difference")
        )

        with first:

            st.metric(
                "Evidence status",
                str(
                    result.get(
                        "evidence_status",
                        "N/A",
                    )
                ),
            )

            st.caption(
                "Available: "
                + format_list(
                    result.get("available_modalities")
                )
            )

        with second:

            st.metric(
                "Score difference (heuristic)",
                difference,
            )

            st.caption(
                f"Threshold: "
                f"{DEFAULT_CONFLICT_THRESHOLD:.2f}"
            )

            st.caption(
                "Independent model scores are not "
                "necessarily comparable."
            )

        with third:

            st.metric(
                "Missing evidence",
                format_list(
                    result.get("missing_evidence")
                ),
            )

        reasons = result.get("escalation_reasons") or []

        if reasons:

            st.markdown(
                "**Escalation / analysis factors**"
            )

            for reason in reasons:

                st.text(str(reason))

        if result.get("processing_errors"):

            st.error(
                "Processing errors were detected. "
                "The assessment requires human review."
            )


# ============================================================
# 17. EXPLAINABILITY AND HUMAN REVIEW
# ============================================================

def render_explainability(result):

    left, right = st.columns(2)

    with left:

        reasoning = (
            result.get("reasoning")
            or "No rationale returned."
        )

        render_card(
            "6. Agent Decision Rationale",
            esc(reasoning),
        )

    with right:

        recommendation = (
            result.get("recommended_next_action")
            or "Conduct human review if uncertain."
        )

        render_card(
            "7. Human Review Recommendation",
            esc(recommendation)
            + """
            <p>
                No automatic payment blocking.
                Final decisions remain with human reviewers.
            </p>
            """,
        )

    limitations = result.get("limitations") or []

    if isinstance(limitations, str):
        limitations = [limitations]

    limitation_html = "".join(
        f"<li>{esc(item)}</li>"
        for item in limitations
    )

    if not limitation_html:

        limitation_html = (
            "<li>No additional limitations returned.</li>"
        )

    render_card(
        "8. Assessment Limitations",
        f"<ul>{limitation_html}</ul>",
    )

    with st.expander(
        "View privacy-restricted structured JSON response"
    ):

        st.caption(
            "Allowlisted summary only. Raw inputs, "
            "snippets and internal error details "
            "are excluded."
        )

        st.json(safe_json(result))


# ============================================================
# 18. COMPLETE ASSESSMENT RESULT
# ============================================================



# ============================================================
# LIVE TRANSACTION EXPLAINABILITY — TREESHAP
# ============================================================

@st.cache_resource
def load_shap_transaction_bundle():

    import joblib

    return joblib.load(TRANSACTION_MODEL_PATH)


def render_transaction_shap(transaction, result):

    transaction_result = result.get(
        "transaction_result"
    )

    if not isinstance(transaction, dict):

        return

    if not isinstance(transaction_result, dict):

        return

    try:

        original_score = float(
            transaction_result["score"]
        )

        if not math.isfinite(original_score):

            return

        if not 0 <= original_score <= 1:

            return

    except (KeyError, TypeError, ValueError):

        return

    st.divider()

    st.markdown(
        "#### 9. Transaction Explainability — TreeSHAP"
    )

    st.caption(
        "Local feature attribution for the original "
        "Random Forest transaction model."
    )

    with st.expander(
        "View transaction feature contributions",
        expanded=True,
    ):

        try:

            import pandas as pd
            from explainability import explain_transaction

            with st.spinner("Calculating TreeSHAP..."):

                bundle = load_shap_transaction_bundle()

                # Convert raw dashboard transaction
                # to the trained model's feature format.
                model_features = {}

                for feature in bundle["feature_columns"]:

                    if feature.startswith("type_"):

                        model_features[feature] = int(
                            transaction["type"]
                            == feature[5:]
                        )

                    else:

                        model_features[feature] = (
                            transaction[feature]
                        )

                explanation = explain_transaction(
                    bundle,
                    model_features,
                    top_k=5,
                )

            if not isinstance(explanation, dict):
                raise TypeError(
                    "Explanation must be a dictionary."
                )

            # Show available fields for debugging.
            st.caption(
                "Explanation generated successfully."
            )

            def get_field(data, names):

                for name in names:

                    if (
                        name in data
                        and data[name] is not None
                    ):
                        return data[name]

                return None

            probability = get_field(
                explanation,
                [
                    "model_output",
                    "model_probability",
                    "probability",
                    "predicted_probability",
                    "prediction",
                    "fraud_probability",
                ],
            )

            baseline = get_field(
                explanation,
                [
                    "base",
                    "base_value",
                    "baseline",
                    "expected_value",
                    "baseline_probability",
                    "base_probability",
                ],
            )

            verified = get_field(
                explanation,
                [
                    "additivity_verified",
                    "verified",
                ],
            )

            features = get_field(
                explanation,
                [
                    "features",
                    "top_features",
                    "contributions",
                    "feature_contributions",
                ],
            )

            if features is None:

                st.caption(
                    "Available output fields: "
                    + ", ".join(explanation.keys())
                )

                raise ValueError(
                    "Feature list field not recognized."
                )

            if not isinstance(features, list):

                raise TypeError(
                    "Feature contributions are not a list."
                )

            rows = []

            for item in features:

                if not isinstance(item, dict):
                    continue

                name = get_field(
                    item,
                    [
                        "feature",
                        "name",
                        "feature_name",
                    ],
                )

                contribution = get_field(
                    item,
                    [
                        "contribution",
                        "shap_value",
                        "value",
                        "shap",
                    ],
                )

                if name is None or contribution is None:
                    continue

                rows.append({
                    "Feature": str(name),
                    "Contribution": float(contribution),
                })

            if not rows:

                if features:
                    st.caption(
                        "Feature fields: "
                        + ", ".join(
                            features[0].keys()
                        )
                    )

                raise ValueError(
                    "No readable feature contributions."
                )

            # Summary metrics.
            col1, col2, col3 = st.columns(3)

            with col1:

                if probability is not None:

                    st.metric(
                        "Model probability",
                        f"{float(probability):.2%}",
                    )

            with col2:

                if baseline is not None:

                    st.metric(
                        "SHAP baseline",
                        f"{float(baseline):.2%}",
                    )

            with col3:

                st.metric(
                    "Additivity",
                    (
                        "Verified"
                        if verified is True
                        else "Not reported"
                        if verified is None
                        else "Not verified"
                    ),
                )

            # Actual feature attribution graph.
            st.markdown(
                "**Top transaction feature contributions**"
            )

            st.caption(
                "Positive = increases model output. "
                "Negative = decreases model output."
            )

            chart_data = (
                pd.DataFrame(rows)
                .sort_values("Contribution")
                .set_index("Feature")
            )

            st.bar_chart(
                chart_data,
                horizontal=True,
            )

            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                use_container_width=True,
            )

            st.info(
                "TreeSHAP explains the transaction "
                "model only, not the SMS model or "
                "the final LangGraph decision. "
                "These contributions do not prove "
                "fraud. Human review is required."
            )

        except Exception as exc:

            st.warning(
                "TreeSHAP visualization could not "
                "be generated."
            )

            st.code(
                f"{type(exc).__name__}: {exc}"
            )

            st.caption(
                "The original risk assessment "
                "remains unchanged."
            )



def render_assessment_result(result):

    st.divider()

    st.markdown("#### Assessment Result")

    decision = str(
        result.get("decision", "INVALID_INPUT")
    )

    label, subtitle, color = DECISIONS.get(
        decision,
        (
            "Unknown decision",
            "Review the assessment manually.",
            "#94a3b8",
        ),
    )

    st.markdown(
        f"""
        <div class="fg-banner"
             style="
                border:1px solid {color};
                border-left:5px solid {color};
             ">

            <div class="fg-label">
                {esc(label)}
            </div>

            <div class="fg-value"
                 style="color:{color}">
                {esc(decision)}
            </div>

            <div>{esc(subtitle)}</div>

        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:

        render_modality_card(
            "1. Transaction Model Assessment",
            result.get("transaction_result"),
            "Transaction not provided or unavailable.",
        )

    with right:

        render_modality_card(
            "2. SMS Spam Probability",
            result.get("text_result"),
            "Communication not provided or unavailable.",
        )

    left, right = st.columns(2)

    with left:

        render_financial_indicators(result)

    with right:

        render_masked_evidence(result)

    render_evidence_analysis(result)

    render_explainability(result)


# ============================================================
# 19. PAGE 1 — RISK ASSESSMENT
# ============================================================

def render_risk_assessment():

    render_hero(
        "Agentic Financial Risk Intelligence",
        "Financial Exploitation Risk Assessment",
        "Provide transaction evidence, communication "
        "evidence, or both. The LangGraph workflow "
        "validates inputs, queries trained models, "
        "checks heuristic score disagreement and "
        "recommends a transparent action.",
    )

    render_demo_scenarios()

    transaction, message = render_evidence_inputs()

    if st.button(
        "Analyze Financial Risk",
        type="primary",
        use_container_width=True,
    ):

        execute_assessment(
            transaction,
            message,
        )

    if st.session_state.last_error:

        st.error(st.session_state.last_error)

    result = st.session_state.last_result

    if isinstance(result, dict):

        render_assessment_result(result)

        render_transaction_shap(
            st.session_state.get(
                "last_shap_transaction"
            ),
            result,
        )


# ============================================================
# 20. PAGE 2 — AGENT WORKFLOW
# ============================================================

def render_agent_workflow():

    render_hero(
        "LangGraph Architecture",
        "Multi-Agent Orchestration Workflow",
        "Six workflow nodes combine the original "
        "transaction model with explainable "
        "communication intelligence.",
    )

    result = st.session_state.last_result

    statuses = {}

    if isinstance(result, dict):

        statuses = result.get("node_statuses") or {}

    if not isinstance(statuses, dict):

        statuses = {}

    if statuses:

        st.info("Showing returned node statuses.")

    else:

        st.info(
            "No reported execution statuses available. "
            "The topology below is a design overview."
        )

    nodes = [

        (
            "input_validation",
            "Input Validation",
            "Validates optional transaction and "
            "communication inputs.",
        ),

        (
            "transaction_risk",
            "Transaction Analysis",
            "Calls the original baseline transaction "
            "model when transaction evidence exists.",
        ),

        (
            "communication_risk",
            "Communication Intelligence",
            "Combines the SMS spam proxy with ten "
            "heuristic indicator categories and "
            "masked evidence snippets.",
        ),

        (
            "evidence_analysis",
            "Evidence Analysis",
            "Checks missing evidence, processing errors "
            "and heuristic score disagreement.",
        ),

        (
            "decision",
            "Decision Routing",
            "Applies transparent precedence rules and "
            "routes uncertain cases for human review.",
        ),

        (
            "final_response",
            "Explainable Response",
            "Returns model scores, indicators, "
            "limitations and review guidance.",
        ),
    ]

    left, right = st.columns([1.25, 1])

    with left:

        st.markdown("#### Graph Topology")

        for index, node in enumerate(nodes):

            key, title, description = node

            status = statuses.get(key)

            badge = ""

            if status:

                badge = (
                    f'<span class="fg-badge">'
                    f'{esc(status)}</span>'
                )

            st.markdown(
                f"""
                <div class="fg-node">

                    <small>NODE {index + 1}</small>

                    <br>

                    <b>{esc(title)}</b>

                    {badge}

                    <br>

                    {esc(description)}

                </div>
                """,
                unsafe_allow_html=True,
            )

            if index < len(nodes) - 1:

                if index == 0:

                    arrow = (
                        "↓ Valid modality | No valid modality "
                        "skips to evidence analysis"
                    )

                else:

                    arrow = "↓"

                st.markdown(
                    f'<div class="fg-arrow">'
                    f'{esc(arrow)}</div>',
                    unsafe_allow_html=True,
                )

    with right:

        st.markdown("#### Latest Returned Outcome")

        if isinstance(result, dict):

            st.json(safe_json(result))

        else:

            st.info(
                "Run an assessment on the "
                "Risk Assessment page."
            )

        st.markdown("#### Decision Precedence")

        rules = [

            "Processing error → ASSESSMENT_ERROR",

            "No valid input → INVALID_INPUT",

            "Priority indicators → "
            "PRIORITY_HUMAN_REVIEW",

            "Heuristic score conflict → "
            "EVIDENCE_CONFLICT_REVIEW",

            "Missing modality → "
            "INCOMPLETE_EVIDENCE_REVIEW",

            "Both HIGH → ELEVATED_RISK_SUPPORT",

            "Both LOW with no indicators → "
            "LOW_RISK_SUPPORT",

            "Intermediate or mixed signals → "
            "INCOMPLETE_EVIDENCE_REVIEW",
        ]

        for index, rule in enumerate(rules, 1):

            st.write(f"{index}. {rule}")

        st.caption(
            "This is a dashboard summary of the "
            "intended rules. Actual returned decisions "
            "are shown above."
        )


# ============================================================
# 21. MODEL METRICS COMPONENT
# ============================================================

def render_metrics_section(
    title,
    subtitle,
    metrics,
    error,
    source,
):

    st.markdown(f"### {title}")

    st.caption(subtitle)

    if error or metrics is None:

        st.warning(
            error or f"Metrics unavailable: {source}"
        )

        return

    metric_keys = {

        "accuracy": "Accuracy",

        "precision": "Precision",

        "recall": "Recall",

        "f1_score": "F1-score",

        "average_precision": "Average precision",
    }

    valid_metrics = []

    for key, label in metric_keys.items():

        value = metrics.get(key)

        if isinstance(value, bool):

            continue

        if not isinstance(value, (int, float)):

            continue

        if not math.isfinite(value):

            continue

        if not 0 <= value <= 1:

            continue

        valid_metrics.append((label, value))

    if valid_metrics:

        columns = st.columns(len(valid_metrics))

        for column, metric in zip(
            columns,
            valid_metrics,
        ):

            label, value = metric

            with column:

                render_card(
                    label,
                    f"""
                    <div class="fg-value">
                        {value:.4f}
                    </div>
                    {value:.2%}
                    """,
                )

    else:

        st.warning(
            "No recognized probability metrics "
            "are available."
        )

    if "confusion_matrix" in metrics:

        st.markdown("**Confusion matrix**")

        st.write(metrics["confusion_matrix"])

    else:

        st.caption(
            f"Confusion matrix is not stored in {source}."
        )


# ============================================================
# 22. PAGE 3 — MODEL PERFORMANCE
# ============================================================

def render_model_performance():

    render_hero(
        "Saved Evaluation Artifacts",
        "Model Performance Overview",
        "Metrics are loaded from local JSON reports. "
        "The models use separate, independent "
        "datasets and do not share a common test set.",
    )

    st.warning(
        "These are individual model metrics, not "
        "multimodal financial exploitation performance. "
        "Fraud accuracy alone is misleading under "
        "extreme class imbalance."
    )

    transaction_metrics, transaction_error = (
        load_json_report(
            str(TRANSACTION_METRICS_PATH)
        )
    )

    text_metrics, text_error = load_json_report(
        str(TEXT_METRICS_PATH)
    )

    render_metrics_section(
        "Transaction Risk Model",
        "Random Forest on a synthetic PaySim "
        "transaction subset.",
        transaction_metrics,
        transaction_error,
        "transaction_metrics.json",
    )

    st.divider()

    render_metrics_section(
        "Communication Risk Model",
        "TF-IDF and Logistic Regression on "
        "UCI SMS Spam Collection (proxy).",
        text_metrics,
        text_error,
        "text_metrics.json",
    )

    st.divider()

    st.markdown(
        "#### Why accuracy alone is misleading"
    )

    st.write(
        "A model can achieve high accuracy while "
        "missing rare fraud cases. Precision measures "
        "how many flagged cases are positive. Recall "
        "measures how many actual positives are caught. "
        "Average precision summarizes the "
        "precision–recall ranking."
    )

    st.info(
        "The optimized transaction candidate is "
        "experimental and is not automatically "
        "substituted for the baseline model."
    )

    st.caption(
        "Only recognized values stored in the "
        "reports are displayed. No values are "
        "fabricated."
    )


# ============================================================
# 23. PAGE 4 — ABOUT PROJECT
# ============================================================

def render_about_project():

    render_hero(
        "Academic Mini-Project Documentation",
        "About FairGuard AI",
        "Agentic Multimodal AI Framework for "
        "Financial Exploitation Detection using MLOps.",
    )

    left, right = st.columns(2)

    with left:

        render_card(
            "Motivation",
            "Financial exploitation can combine payment "
            "activity with deceptive or coercive "
            "communication. FairGuard AI explores "
            "combining both evidence types under "
            "transparent review rules.",
        )

        render_card(
            "Agentic Orchestration and ML",
            "Random Forest on PaySim transaction "
            "features; TF-IDF and Logistic Regression "
            "on UCI SMS spam data; six-node LangGraph "
            "orchestration with rule-based "
            "communication indicators.",
        )

    with right:

        render_card(
            "Human-in-the-loop",
            "The prototype supports human reviewers. "
            "It does not block payments or establish "
            "confirmed fraud. Missing or uncertain "
            "evidence is handled cautiously.",
        )

        render_card(
            "MLOps Status",
            "Local MLflow experiment tracking and model "
            "artifact logging have been demonstrated "
            "separately. Dataset drift monitoring, "
            "automated deployment pipelines and "
            "production lifecycle management remain "
            "future improvements.",
        )

    st.markdown(
        "#### Dataset and System Limitations"
    )

    limitations = [

        "PaySim is synthetic mobile-money data, "
        "not real banking data.",

        "SMS spam is a proxy; promotional spam "
        "differs from targeted phishing.",

        "Transaction and communication datasets "
        "are independent and unpaired.",

        "Outputs are review indicators, not "
        "confirmed fraud classifications.",

        "The 0.40 conflict threshold is heuristic; "
        "independent model probabilities are not "
        "necessarily calibrated or directly "
        "comparable.",

        "Academic prototype only, not a production "
        "financial security system.",
    ]

    for limitation in limitations:

        st.write("• " + limitation)


# ============================================================
# 24. MAIN APPLICATION ENTRY POINT
# ============================================================



# ==========================================================
# RESEARCH EVALUATION DASHBOARD
# ==========================================================

def render_research_evaluation():
    """Display verified retrospective transaction experiments."""

    import pandas as pd
    import streamlit as st

    research_dir = BASE_DIR / "reports" / "research"

    st.markdown(
        "## Research Evaluation"
    )

    st.caption(
        "Retrospective evaluation of transaction detection models "
        "on a reconstructed PaySim held-out test split."
    )

    st.markdown("### 1. Evaluation dataset")

    a, b, c, d = st.columns(4)

    a.metric("Test transactions", "60,000")
    b.metric("Fraud cases", "36")
    c.metric("Non-fraud cases", "59,964")
    d.metric("Fraud prevalence", "0.06%")

    st.info(
        "Both training scripts used the same stratified outer "
        "split with random_state=42. The reconstructed test set "
        "had zero overlap with the reconstructed outer training "
        "portion. This is retrospective evaluation, not fresh "
        "external validation."
    )

    st.divider()

    # ------------------------------------------------------
    # Common threshold comparison
    # ------------------------------------------------------

    st.markdown(
        "### 2. Controlled model comparison"
    )

    st.caption(
        "All three models evaluated at threshold 0.50."
    )

    comparison = pd.DataFrame(
        [
            {
                "Model": "Majority baseline",
                "Precision": 0.0,
                "Recall": 0.0,
                "F1": 0.0,
                "F2": 0.0,
                "Average precision": 0.000600,
                "Fraud detected": 0,
                "Fraud missed": 36,
                "False positives": 0,
            },
            {
                "Model": "Original Random Forest",
                "Precision": 0.326087,
                "Recall": 0.416667,
                "F1": 0.365854,
                "F2": 0.394737,
                "Average precision": 0.362033,
                "Fraud detected": 15,
                "Fraud missed": 21,
                "False positives": 31,
            },
            {
                "Model": "Optimized candidate",
                "Precision": 0.684211,
                "Recall": 0.361111,
                "F1": 0.472727,
                "F2": 0.398773,
                "Average precision": 0.445855,
                "Fraud detected": 13,
                "Fraud missed": 23,
                "False positives": 6,
            },
        ]
    )

    st.dataframe(
        comparison.style.format(
            {
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
                "F2": "{:.4f}",
                "Average precision": "{:.6f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "The majority baseline achieves 99.94% accuracy "
        "while detecting zero fraud cases. Accuracy alone "
        "is therefore insufficient for this dataset."
    )

    st.divider()

    # ------------------------------------------------------
    # Validation-selected operating point
    # ------------------------------------------------------

    st.markdown(
        "### 3. Optimized candidate: threshold trade-off"
    )

    st.caption(
        "Threshold 0.25 was selected using validation data. "
        "Both operating points were subsequently evaluated "
        "on the reconstructed historical test split."
    )

    thresholds = pd.DataFrame(
        [
            {
                "Threshold": 0.50,
                "Precision": 0.684211,
                "Recall": 0.361111,
                "F1": 0.472727,
                "F2": 0.398773,
                "True positives": 13,
                "False positives": 6,
                "False negatives": 23,
                "True negatives": 59958,
            },
            {
                "Threshold": 0.25,
                "Precision": 0.265625,
                "Recall": 0.472222,
                "F1": 0.340000,
                "F2": 0.408654,
                "True positives": 17,
                "False positives": 47,
                "False negatives": 19,
                "True negatives": 59917,
            },
        ]
    )

    st.dataframe(
        thresholds.style.format(
            {
                "Threshold": "{:.2f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
                "F2": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    left, right = st.columns(2)

    with left:
        st.metric(
            "Recall at threshold 0.25",
            "47.22%",
            "+11.11 percentage points",
        )

    with right:
        st.metric(
            "False positives at 0.25",
            "47",
            "+41 compared with 0.50",
            delta_color="inverse",
        )

    st.markdown(
        "**Interpretation:** Lowering the threshold detects "
        "more fraudulent transactions but increases false "
        "alarms. The candidate remains experimental; the "
        "original dashboard model has not been replaced."
    )

    st.divider()

    # ------------------------------------------------------
    # Genuine generated figures
    # ------------------------------------------------------

    def show_research_figure(filename, title, explanation):
        st.markdown(f"#### {title}")
        path = research_dir / filename

        if path.is_file():
            st.image(
                str(path),
                use_container_width=True,
            )
            st.caption(explanation)
        else:
            st.warning(
                f"Research artifact unavailable: {filename}"
            )

    st.markdown("### 4. Precision–Recall analysis")

    show_research_figure(
        "precision_recall.png",
        "Precision–Recall Curve",
        "Generated from the reconstructed 60,000-row test set. "
        "Average precision measures ranking performance.",
    )

    st.markdown("### 5. Confusion matrix analysis")

    tabs = st.tabs(
        [
            "Majority baseline",
            "Original Random Forest",
            "Optimized candidate",
        ]
    )

    matrix_files = [
        "confusion_matrix_majority_baseline.png",
        "confusion_matrix_original_random_forest.png",
        "confusion_matrix_optimized_candidate.png",
    ]

    for tab, filename in zip(tabs, matrix_files):
        with tab:
            show_research_figure(
                filename,
                "Actual confusion matrix",
                "True negatives, false positives, false negatives "
                "and true positives from the historical test split.",
            )

    st.markdown("### 6. Probability calibration")

    show_research_figure(
        "calibration_curve.png",
        "Calibration Curve",
        "Compares predicted probabilities with observed fraud "
        "frequencies. Interpret cautiously because the test "
        "set contains only 36 positive cases.",
    )

    st.markdown("### 7. Threshold sensitivity")

    original_tab, candidate_tab = st.tabs(
        ["Original model", "Optimized candidate"]
    )

    with original_tab:
        show_research_figure(
            "threshold_analysis_original_random_forest.png",
            "Original model threshold sensitivity",
            "Generated from the original model probabilities.",
        )

    with candidate_tab:
        show_research_figure(
            "threshold_analysis_optimized_candidate.png",
            "Optimized candidate threshold sensitivity",
            "Shows the trade-off between classification "
            "metrics across decision thresholds.",
        )

    st.divider()

    # ------------------------------------------------------
    # Downloadable research tables
    # ------------------------------------------------------

    st.markdown("### 8. Research artifacts")

    artifact_files = [
        ("Model comparison CSV", "model_comparison.csv"),
        (
            "Original threshold analysis CSV",
            "threshold_analysis_original_random_forest.csv",
        ),
        (
            "Candidate threshold analysis CSV",
            "threshold_analysis_optimized_candidate.csv",
        ),
        ("Experiment metadata JSON", "experiment_metadata.json"),
    ]

    for label, filename in artifact_files:
        path = research_dir / filename

        if path.is_file():
            st.download_button(
                label=f"Download {label}",
                data=path.read_bytes(),
                file_name=filename,
                mime=(
                    "application/json"
                    if filename.endswith(".json")
                    else "text/csv"
                ),
                key=f"research_download_{filename}",
            )
        else:
            st.caption(f"Unavailable: {filename}")

    st.divider()

    # ------------------------------------------------------
    # Research limitations
    # ------------------------------------------------------

    st.markdown("### 9. Research limitations")

    st.markdown(
        """
- PaySim transactions are synthetic.
- Only 36 fraud cases were present in the test split.
- The test split was reconstructed from historical experiments.
- Results are retrospective, not fresh external validation.
- Communication spam detection is a proxy task, not direct
  financial exploitation ground truth.
- Transaction and communication modalities were not evaluated
  on jointly labelled real-world cases.
- SHAP explanations describe model contributions, not causality.
- Human review remains necessary for consequential decisions.
- No model should be considered production-validated from these
  experiments alone.
        """
    )

    st.success(
        "Research evaluation artifacts generated successfully. "
        "Existing transaction models and agent workflow remain "
        "separate from this reporting page."
    )

    st.caption(
        "FairGuard AI — Explainable multimodal financial risk "
        "assessment prototype."
    )


def main():

    configure_page()

    init_session_state()

    page = render_sidebar()

    if page == "Risk Assessment":

        render_risk_assessment()

    elif page == "Agent Workflow":

        render_agent_workflow()

    elif page == "Model Performance":

        render_model_performance()

    elif page == "Research Evaluation":
        render_research_evaluation()

    elif page == "About Project":

        render_about_project()


if __name__ == "__main__":

    main()