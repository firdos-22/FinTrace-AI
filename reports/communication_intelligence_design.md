# FairGuard AI — Communication Intelligence Design (Phase 6)

## 1. Architecture Overview
`communication_intelligence.py` is a standalone, explainable analysis layer that sits beside the existing SMS spam classifier (`predict_text.py`) without modifying any trained model, LangGraph node, or Streamlit page.

```text
Raw Communication Text
        │
        ├──► Input Validation (rejects non-string / empty / whitespace-only)
        │
        ├──► Branch A: Existing ML Model (predict_text.py -> models/text_risk_model.joblib)
        │         └─ Outputs: spam_probability, spam_risk_level (SMS spam proxy ONLY)
        │
        └──► Branch B: Rule-Based Financial Exploitation Indicators
                  ├─ Sentence-level educational/defensive phrasing check
                  ├─ 10 bounded regex indicator categories
                  ├─ Privacy masking on extracted evidence snippets ONLY
                  └─ Outputs: detected_indicators, evidence_snippets,
                              indicator_count, heuristic_review_level
                                    │
                                    ▼
              Dynamic Explanation + Conservative Decision-Support Action
              + Explicit Scientific Limitations (zero disk logging)
```

## 2. Distinction Between ML Spam Model and Exploitation Indicators
| Dimension | Branch A: ML Spam Model | Branch B: Exploitation Indicators |
| :--- | :--- | :--- |
| Source | Trained `TfidfVectorizer + LogisticRegression` (`models/text_risk_model.joblib`) | Transparent, manually authored regex rules |
| Training / Data | UCI SMS Spam Collection (`ham` vs. `spam`) | Domain-inspired social-engineering patterns |
| Output Type | Continuous probability (`spam_probability`) + thresholded level (`LOW`/`MEDIUM`/`HIGH`) | Binary matches, masked snippets, categorical `heuristic_review_level` |
| What It Means | Likelihood of resembling UCI SMS spam | Presence of heuristic text patterns associated with financial coercion/scams |
| What It Does NOT Mean | **Not** a validated financial exploitation/fraud probability | **Not** a learned probability or calibrated confidence score |

## 3. Implemented Rule Categories
1. `urgent_payment_pressure` (high severity): urgency combined with payment/transfer demands.
2. `account_suspension_threat` (high severity): threats that an account, card, wallet, UPI, or KYC will be blocked/suspended.
3. `otp_or_credential_request` (high severity): requests asking the user to share/submit OTP, PIN, CVV, MPIN, or password.
4. `impersonation_claim`: claims of originating from a bank, RBI, tax agency, cyber cell, customs, or police.
5. `reward_or_lottery_claim`: lottery, jackpot, cash prize, or reward claim solicitations.
6. `money_transfer_request`: direct instructions/requests to send, transfer, wire, or deposit money.
7. `suspicious_url_pattern`: shortened URLs, IP-based URLs, verification/reward paths, or click-link prompts.
8. `threats_or_coercion` (high severity): arrest warrants, legal action, prosecution, blackmail, or penalty threats.
9. `advance_fee_request` (high severity): processing/registration/clearance/tax fees requested before releasing funds.
10. `secrecy_or_isolation_language` (high severity): instructions to keep communication secret or avoid informing family/bank.

Each rule uses bounded regex spans and runs sentence-by-sentence. Sentences matching clear protective/educational phrasing (e.g., `"Educational tip"`, `"Never share"`, `"Report phishing"`) are skipped to avoid overflagging awareness material.

## 4. Categorical Review Level & Recommendations
- `INVALID_INPUT` → `provide valid input`
- `NO_OBVIOUS_INDICATOR` → `no obvious indicator`
- `REVIEW_RECOMMENDED` → `review recommended` (1 matched indicator or `MEDIUM`/`HIGH` spam proxy)
- `PRIORITY_HUMAN_REVIEW` → `priority human review` (2+ indicators, or a high-severity indicator paired with `MEDIUM`/`HIGH` spam proxy)

## 5. Evidence Masking & Privacy
- `mask_sensitive_text()` redacts:
  - URLs (`[URL_REDACTED]`)
  - Email addresses (`[EMAIL_REDACTED]`)
  - Phone numbers (`[PHONE_REDACTED]`)
  - OTP-like numeric sequences (`[OTP_REDACTED]`)
- Masking applies strictly to `evidence_snippets`. The original unmasked string is passed to `predict_text.py` so model behavior is unchanged.
- No raw user text or analysis outputs are written to disk by `communication_intelligence.py`.

## 6. Limitations
- SMS spam probability from UCI `SMSSpamCollection` is only a proxy and cannot detect all modern banking/OTP phishing styles (e.g., recall `0.6641` on the spam test split).
- Rule-based indicators are brittle against paraphrasing, typos, obfuscation, and non-English or code-mixed messages.
- A low spam probability or zero matched indicators never guarantees a message is safe.
- A high spam probability or matched indicator never proves financial exploitation.
- Educational/defensive phrase filtering could potentially be imitated by an adversary.
- Demo cases in `demo_communication_intelligence.py` are synthetic functional examples, not a labeled benchmark dataset.

## 7. Future Integration Plan (Not Implemented in Phase 6)
- **LangGraph (`agent_graph.py`)**: Replace or enrich `communication_risk_agent` to store both ML spam proxy results and rule-based exploitation indicators in `FairGuardState`, while keeping `Decision Agent` conservative and transparent.
- **Streamlit (`app.py`)**: Display ML spam score and rule-based evidence snippets side by side in separate cards so users never confuse spam probability with exploitation indicators.
- **MLflow (`mlflow_tracking.py`)**: Track rule-set version tags alongside model runs if evaluated on a properly labeled, consented phishing/exploitation dataset in the future.

## 8. Ethical & Privacy Considerations
- Human-in-the-loop review is required before taking punitive action on user accounts.
- Minimization: only masked snippets should be displayed in analyst views or logs.
- Transparency: analysts see exact indicator categories and understand the proxy limitation of the spam model.
- Academic scope: FairGuard AI is an educational prototype, not a production financial crime engine.
