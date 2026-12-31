# FairGuard AI — Transaction Fraud Optimization Summary (Phase 5)

## Dataset & Split Design
- Dataset path: `C:\Users\Windows\Documents\FairGuardAI\data\raw\PS_20174392719_1491204439457_log.csv`
- Subset rows: `300,000`
- Total class distribution: `{'0': 299819, '1': 181}`
- Training split (64%): `192,000` rows (`116` fraud)
- Validation split (16%, threshold selection only): `48,000` rows (`29` fraud)
- Held-out test split (20%, identical to `train_transaction.py`, untouched until final evaluation): `60,000` rows (`36` fraud)
- Random state: `42`

## Threshold Selection Rule (Validation Only)
- Candidates: `[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]`
- Rule: Maximize validation recall subject to validation precision >= 0.30; tie-break by validation F2-score, then validation precision, then higher threshold. Fallback if no threshold meets precision constraint: maximize validation F2-score (tie-break by validation precision, then higher threshold).

## Held-Out Test Comparison

| Experiment | Algorithm | Threshold | Val Constraint Met | Accuracy | Precision | Recall | F1 | F2 | AP | FP | FN | Train Time (s) |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp_A | RandomForestClassifier | 0.50 | Yes | 0.9991 | 0.2979 | 0.3889 | 0.3373 | 0.3665 | 0.3662 | 33 | 22 | 9.27 |
| Exp_B | RandomForestClassifier | 0.35 | Yes | 0.9987 | 0.2162 | 0.4444 | 0.2909 | 0.3670 | 0.3662 | 58 | 20 | 0.00 |
| Exp_C | RandomForestClassifier | 0.25 | Yes | 0.9989 | 0.2656 | 0.4722 | 0.3400 | 0.4087 | 0.4459 | 47 | 19 | 17.06 |
| Exp_D | HistGradientBoostingClassifier | 0.65 | No (fallback) | 0.9960 | 0.0741 | 0.5000 | 0.1290 | 0.2326 | 0.1824 | 225 | 18 | 1.60 |

## Reference: Previously Saved Production Model (`reports/transaction_metrics.json`)
Note: Trained previously by `train_transaction.py` on all 240,000 `X_train_full` rows with fixed threshold `0.50` (not overwritten).
- Accuracy: `0.9991333333333333`
- Precision: `0.32608695652173914`
- Recall: `0.4166666666666667`
- F1-score: `0.36585365853658536`
- Average precision: `0.36203315195729485`

## Selected Candidate (Chosen Using Validation Metrics Only)
- Winner: **Experiment C: Alt-Weighted RF {0:1, 1:100} (validation-tuned)** (`Exp_C`)
- Selected threshold: `0.25`
- Saved separately to: `C:\Users\Windows\Documents\FairGuardAI\models\transaction_optimized_candidate.joblib`
- Production model `C:\Users\Windows\Documents\FairGuardAI\models\transaction_risk_model.joblib` was **not** overwritten.

## MLflow Tracking Status
- MLflow logging was not requested (run with `--mlflow` to log experiments).
