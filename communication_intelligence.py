"""Explainable financial exploitation communication analysis layer (Phase 6).

Combines two clearly separated signals without modifying or retraining any model:
  1. Existing SMS spam classifier inference via predict_text.py
     (estimates SMS spam probability — NOT a validated financial fraud probability).
  2. Transparent, bounded rule-based financial exploitation indicators with
     privacy-masked evidence snippets and a categorical review level.

Privacy guarantee:
  - Raw user communication is never written to disk by this module.
  - Sensitive values (OTPs, emails, phone numbers, URLs) are masked in
    evidence snippets only; the original text is passed unmodified to the
    existing spam classifier for inference.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Pattern, Tuple

from predict_text import load_text_model, predict_text


# ---------------------------------------------------------------------------
# Privacy masking patterns (applied to evidence snippets only)
# ---------------------------------------------------------------------------
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
URL_PATTERN = re.compile(
    r"(?:https?://\S+|www\.\S+)",
    flags=re.IGNORECASE,
)
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3,4}\)|\d{3,5})[\s.-]\d{3,5}[\s.-]?\d{0,4}(?!\w)"
    r"|(?<!\d)(?:\+\d{1,3})?[6-9]\d{9}(?!\d)"
)
LABELED_OTP_PATTERN = re.compile(
    r"(\b(?:otp|pin|cvv|mpin|passcode|verification\s+code|code)\b[\s:=\-is]{0,6})(\d{4,8})\b",
    flags=re.IGNORECASE,
)
STANDALONE_OTP_PATTERN = re.compile(r"\b\d{6,8}\b")


def mask_sensitive_text(text: str) -> str:
    """Mask URLs, emails, phone numbers, and OTP-like numeric sequences."""
    masked = URL_PATTERN.sub("[URL_REDACTED]", text)
    masked = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", masked)
    masked = LABELED_OTP_PATTERN.sub(r"\1[OTP_REDACTED]", masked)
    masked = PHONE_PATTERN.sub("[PHONE_REDACTED]", masked)
    masked = STANDALONE_OTP_PATTERN.sub("[OTP_REDACTED]", masked)
    return masked


# ---------------------------------------------------------------------------
# Context safeguard for clear educational / defensive advice
# ---------------------------------------------------------------------------
EDUCATIONAL_CONTEXT_PATTERN = re.compile(
    r"\b("
    r"educational\s+(?:tip|note|message|example)|"
    r"phishing\s+(?:awareness|tip|alert\s+guide|example)|"
    r"security\s+(?:tip|reminder|awareness)|"
    r"never\s+(?:share|send|give|disclose|click)|"
    r"do\s+not\s+(?:share|send|give|disclose|click)|"
    r"don't\s+(?:share|send|give|disclose|click)|"
    r"beware\s+of|"
    r"how\s+to\s+spot|"
    r"avoid\s+(?:sharing|clicking|paying)|"
    r"report\s+(?:phishing|scams?|suspicious\s+messages?)"
    r")\b",
    flags=re.IGNORECASE,
)


def _is_defensive_sentence(sentence: str) -> bool:
    """Return True if a sentence appears to warn against fraud/phishing."""
    return bool(EDUCATIONAL_CONTEXT_PATTERN.search(sentence))


def _split_sentences(text: str) -> List[str]:
    # Avoid splitting after common abbreviations (e.g., "Rs. 25,000", "Mr. Smith", "No. 12").
    protected = re.sub(
        r"\b(Rs|Mr|Mrs|Ms|Dr|No|Ref|Est|Approx)\.\s+",
        lambda m: f"{m.group(1)}<ABBR_DOT> ",
        text.strip(),
        flags=re.IGNORECASE,
    )
    parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    return [p.replace("<ABBR_DOT>", ".").strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# Rule-based financial exploitation indicators (transparent & bounded)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IndicatorRule:
    name: str
    description: str
    patterns: Tuple[Pattern[str], ...]
    high_severity: bool = False


INDICATOR_RULES: Tuple[IndicatorRule, ...] = (
    IndicatorRule(
        name="urgent_payment_pressure",
        description="Urgent language pressuring immediate payment or financial action.",
        patterns=(
            re.compile(
                r"\b(?:urgent(?:ly)?|immediately|asap|right\s+now|within\s+\d+\s*(?:minutes?|mins?|hours?|hrs?)|today\s+only|final\s+notice)\b"
                r".{0,45}\b(?:pay(?:ment)?|transfer|send|settle|remit|deposit|clear\s+dues)\b",
                flags=re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:pay(?:ment)?|transfer|send|deposit)\b.{0,30}"
                r"\b(?:immediately|urgently|right\s+now|asap|within\s+\d+\s*(?:minutes?|mins?|hours?|hrs?)|to\s+avoid\s+(?:suspension|penalty|blocking|arrest))\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=True,
    ),
    IndicatorRule(
        name="account_suspension_threat",
        description="Threat that a bank account, card, wallet, or KYC status will be blocked or suspended.",
        patterns=(
            re.compile(
                r"\b(?:bank\s+)?(?:account|card|wallet|upi|kyc)\b.{0,35}"
                r"\b(?:will\s+be|has\s+been|is\s+being|is)\s+(?:blocked|suspended|frozen|deactivated|locked|closed|terminated|expired)\b",
                flags=re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:suspend|block|freeze|deactivate|close)\s+your\s+(?:bank\s+)?(?:account|card|wallet|upi)\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=True,
    ),
    IndicatorRule(
        name="otp_or_credential_request",
        description="Request asking the recipient to share or submit an OTP, PIN, CVV, or password.",
        patterns=(
            re.compile(
                r"\b(?:share|send|provide|enter|submit|reply\s+with|forward|tell(?:\s+us|\s+me)?|confirm|verify)\b"
                r".{0,28}\b(?:otp|one[- ]time\s+password|pin|mpin|cvv|password|passcode|login\s+details|verification\s+code)\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=True,
    ),
    IndicatorRule(
        name="impersonation_claim",
        description="Message claims to originate from a bank, regulator, government agency, or law enforcement.",
        patterns=(
            re.compile(
                r"\b(?:this\s+is|calling\s+from|message\s+from|alert\s+from|on\s+behalf\s+of|i\s+am\s+from|we\s+are\s+from)\b"
                r".{0,32}\b(?:bank|rbi|income\s+tax|tax\s+department|police|cyber\s+cell|customs|fraud\s+department|security\s+department|official\s+support)\b",
                flags=re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:rbi|cyber\s+cell|income\s+tax|police|customs)\s+(?:officer|official|department|notice|team)\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=False,
    ),
    IndicatorRule(
        name="reward_or_lottery_claim",
        description="Promotional lottery, jackpot, or prize claim soliciting follow-up action.",
        patterns=(
            re.compile(
                r"\b(?:won|winner|selected\s+for|eligible\s+to\s+claim|claim\s+your)\b"
                r".{0,32}\b(?:lottery|jackpot|cash\s+prize|prize\s+money|lucky\s+draw|reward|gift\s+voucher|sweepstakes)\b",
                flags=re.IGNORECASE,
            ),
            re.compile(
                r"\bcongratulations\b.{0,45}\b(?:won|prize|lottery|jackpot|cash\s+reward|lucky\s+winner)\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=False,
    ),
    IndicatorRule(
        name="money_transfer_request",
        description="Direct instruction or request to send, transfer, wire, or deposit money.",
        patterns=(
            re.compile(
                r"\b(?:send|transfer|wire|remit|deposit|pay)\b.{0,28}"
                r"\b(?:money|funds|cash|rs\.?\s*\d[\d,]*|inr\s*\d[\d,]*|usd\s*\d[\d,]*|[\$€£]\s*\d[\d,]*)\b",
                flags=re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:transfer|send|wire|deposit)\b.{0,30}\b(?:to\s+this\s+account|to\s+the\s+safe\s+account|via\s+upi|immediately\s+to)\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=False,
    ),
    IndicatorRule(
        name="suspicious_url_pattern",
        description="Shortened URL, IP-based URL, verification/reward link, or click-link prompt.",
        patterns=(
            re.compile(
                r"https?://(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|cutt\.ly|rb\.gy|shorturl\.at)/\S+",
                flags=re.IGNORECASE,
            ),
            re.compile(
                r"https?://\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?/\S*",
                flags=re.IGNORECASE,
            ),
            re.compile(
                r"https?://\S*(?:verify|login|signin|secure|kyc|claim|reward|prize|unlock|suspend|update-account)\S*",
                flags=re.IGNORECASE,
            ),
            re.compile(
                r"\bclick\s+(?:the\s+|this\s+)?link\b.{0,25}\b(?:claim|verify|login|update|unlock|now|here)\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=False,
    ),
    IndicatorRule(
        name="threats_or_coercion",
        description="Legal, arrest, penalty, exposure, or coercive threats used to pressure action.",
        patterns=(
            re.compile(
                r"\b(?:arrest(?:\s+warrant)?|legal\s+action|court\s+case|prosecut\w*|jail|seize\s+your|"
                r"police\s+complaint|penalty\s+of|blackmail|leak\s+your|expose\s+your)\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=True,
    ),
    IndicatorRule(
        name="advance_fee_request",
        description="Upfront processing, registration, clearance, or tax fee requested before releasing funds/prizes.",
        patterns=(
            re.compile(
                r"\b(?:processing\s+fee|registration\s+fee|advance\s+fee|clearance\s+fee|release\s+fee|"
                r"tax\s+deposit|refundable\s+deposit|upfront\s+(?:fee|payment|deposit))\b",
                flags=re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:pay|deposit|send)\b.{0,25}\bfee\b.{0,30}\b(?:to\s+claim|to\s+receive|to\s+release|to\s+unlock|before\s+receiving)\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=True,
    ),
    IndicatorRule(
        name="secrecy_or_isolation_language",
        description="Instructions telling the recipient to hide the communication from family, bank, or others.",
        patterns=(
            re.compile(
                r"\b(?:do\s+not\s+tell\s+anyone|don't\s+tell\s+anyone|tell\s+no\s+one|"
                r"keep\s+this\s+(?:a\s+)?(?:secret|confidential|private|between\s+us)|"
                r"do\s+not\s+inform|don't\s+inform|never\s+mention\s+this|"
                r"do\s+not\s+discuss\s+with\s+(?:anyone|family|your\s+bank))\b",
                flags=re.IGNORECASE,
            ),
        ),
        high_severity=True,
    ),
)

INDICATOR_DESCRIPTIONS: Dict[str, str] = {
    rule.name: rule.description for rule in INDICATOR_RULES
}
HIGH_SEVERITY_INDICATORS = {
    rule.name for rule in INDICATOR_RULES if rule.high_severity
}

STANDARD_LIMITATIONS: List[str] = [
    "The trained text model estimates SMS spam probability from the UCI SMSSpamCollection dataset — it is NOT a validated financial exploitation or fraud probability.",
    "Rule-based financial exploitation indicators are transparent heuristics, NOT learned probabilities or calibrated confidence scores.",
    "A low spam probability or zero detected indicators does NOT prove a message is safe.",
    "A high spam probability or matched indicator does NOT prove financial exploitation or fraud.",
    "Simple defensive/educational phrasing checks reduce false positives on awareness tips, but attackers could imitate warning language.",
    "Evidence snippets are privacy-masked; raw user communication is never persisted to disk by this module.",
]


# ---------------------------------------------------------------------------
# Lazy cached text model loader (reuses predict_text.py directly)
# ---------------------------------------------------------------------------
_CACHED_TEXT_MODEL = None


def _get_cached_text_model():
    global _CACHED_TEXT_MODEL
    if _CACHED_TEXT_MODEL is None:
        _CACHED_TEXT_MODEL = load_text_model()
    return _CACHED_TEXT_MODEL


# ---------------------------------------------------------------------------
# Evidence extraction & categorical review level
# ---------------------------------------------------------------------------
def extract_exploitation_indicators(
    text: str,
) -> Tuple[List[str], List[Dict[str, str]]]:
    """Run bounded regex rules sentence by sentence and return masked snippets."""
    detected: List[str] = []
    evidence_snippets: List[Dict[str, str]] = []
    seen_indicators = set()

    sentences = _split_sentences(text)
    for sentence in sentences:
        if _is_defensive_sentence(sentence):
            continue

        for rule in INDICATOR_RULES:
            for pattern in rule.patterns:
                match = pattern.search(sentence)
                if match:
                    if rule.name not in seen_indicators:
                        seen_indicators.add(rule.name)
                        detected.append(rule.name)
                    evidence_snippets.append(
                        {
                            "indicator": rule.name,
                            "snippet": mask_sensitive_text(match.group(0).strip()),
                        }
                    )
                    break  # One representative snippet per rule per sentence

    return detected, evidence_snippets


def determine_review_level(
    detected_indicators: List[str],
    spam_risk_level: Optional[str],
) -> Tuple[str, str]:
    """Assign a categorical heuristic review level and recommended action.

    Returns:
        (heuristic_review_level, recommended_action)
    """
    count = len(detected_indicators)
    high_sev_count = sum(1 for name in detected_indicators if name in HIGH_SEVERITY_INDICATORS)

    if count >= 2 or (high_sev_count >= 1 and count >= 2):
        return "PRIORITY_HUMAN_REVIEW", "priority human review"

    if high_sev_count >= 1 and spam_risk_level in {"MEDIUM", "HIGH"}:
        return "PRIORITY_HUMAN_REVIEW", "priority human review"

    if count == 1 or spam_risk_level in {"MEDIUM", "HIGH"}:
        return "REVIEW_RECOMMENDED", "review recommended"

    return "NO_OBVIOUS_INDICATOR", "no obvious indicator"


def _build_explanation(
    spam_probability: Optional[float],
    spam_risk_level: Optional[str],
    detected_indicators: List[str],
    heuristic_review_level: str,
) -> str:
    if spam_probability is None or spam_risk_level is None:
        ml_part = (
            "The trained SMS spam classifier output was unavailable for this input."
        )
    else:
        ml_part = (
            f"The trained text classifier estimates an SMS spam probability of "
            f"{spam_probability:.2%} ({spam_risk_level} spam-proxy level) based on "
            f"its UCI SMS Spam Collection training data; this is not a validated "
            f"financial fraud probability."
        )

    if not detected_indicators:
        rule_part = (
            "The rule-based analysis detected no obvious financial exploitation "
            "indicators in the message text."
        )
    else:
        readable = ", ".join(name.replace("_", " ") for name in detected_indicators)
        rule_part = (
            f"The rule-based analysis additionally detected {len(detected_indicators)} "
            f"indicator(s): {readable}."
        )

    if heuristic_review_level == "PRIORITY_HUMAN_REVIEW":
        action_part = (
            "Combined signals justify priority human review, though they do not "
            "establish financial exploitation or confirmed fraud."
        )
    elif heuristic_review_level == "REVIEW_RECOMMENDED":
        action_part = (
            "These signals justify human review, though they do not establish "
            "financial exploitation."
        )
    else:
        action_part = (
            "No automated alert is recommended from these rules alone; however, "
            "a low spam probability or absence of matched indicators does not "
            "prove the message is safe."
        )

    return f"{ml_part} {rule_part} {action_part}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def analyze_communication(text: str, model: Any = None) -> Dict[str, Any]:
    """Analyze a communication message using the existing spam model and rule layer.

    Args:
        text: Raw communication string (passed unmodified to the spam model).
        model: Optional pre-loaded scikit-learn Pipeline compatible with predict_text.

    Returns:
        Structured dictionary separating ML spam output from heuristic indicators.
    """
    if not isinstance(text, str) or not text.strip():
        return {
            "original_text": text if isinstance(text, str) else "",
            "input_valid": False,
            "spam_probability": None,
            "spam_risk_level": None,
            "detected_indicators": [],
            "evidence_snippets": [],
            "indicator_count": 0,
            "heuristic_review_level": "INVALID_INPUT",
            "explanation": (
                "Input validation failed: communication text must be a non-empty string. "
                "Neither the spam classifier nor the rule-based analyzer was executed."
            ),
            "recommended_action": "provide valid input",
            "limitations": list(STANDARD_LIMITATIONS),
        }

    # Step 1: Run existing trained SMS spam classifier on UNMASKED original text
    spam_probability: Optional[float] = None
    spam_risk_level: Optional[str] = None
    limitations = list(STANDARD_LIMITATIONS)

    try:
        active_model = model if model is not None else _get_cached_text_model()
        ml_result = predict_text(text, model=active_model)
        spam_probability = float(ml_result["score"])
        spam_risk_level = str(ml_result["risk_level"])
    except Exception as exc:
        limitations.append(
            f"SMS spam model inference was unavailable ({type(exc).__name__}); "
            "only rule-based indicators were evaluated."
        )

    # Step 2: Run transparent rule-based exploitation indicator extraction
    detected_indicators, evidence_snippets = extract_exploitation_indicators(text)

    # Step 3: Derive categorical heuristic review level & recommendation
    heuristic_review_level, recommended_action = determine_review_level(
        detected_indicators=detected_indicators,
        spam_risk_level=spam_risk_level,
    )

    # Step 4: Build dynamic, honest natural-language explanation
    explanation = _build_explanation(
        spam_probability=spam_probability,
        spam_risk_level=spam_risk_level,
        detected_indicators=detected_indicators,
        heuristic_review_level=heuristic_review_level,
    )

    return {
        "original_text": text,
        "input_valid": True,
        "spam_probability": spam_probability,
        "spam_risk_level": spam_risk_level,
        "detected_indicators": detected_indicators,
        "evidence_snippets": evidence_snippets,
        "indicator_count": len(detected_indicators),
        "heuristic_review_level": heuristic_review_level,
        "explanation": explanation,
        "recommended_action": recommended_action,
        "limitations": limitations,
    }
