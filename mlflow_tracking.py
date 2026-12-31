from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json

import mlflow
from mlflow.exceptions import MlflowException


# Project-local persistent MLflow storage (SQLite backend + local artifacts folder)
PROJECT_ROOT = Path(__file__).resolve().parent
MLFLOW_DATA_DIR = PROJECT_ROOT / "mlflow_data"
TRACKING_DB_PATH = MLFLOW_DATA_DIR / "mlflow.db"
ARTIFACT_ROOT_DIR = MLFLOW_DATA_DIR / "mlartifacts"

TRACKING_URI = f"sqlite:///{TRACKING_DB_PATH.as_posix()}"
EXPERIMENT_NAME = "FairGuardAI"


def _ensure_storage_dirs() -> None:
    MLFLOW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_ROOT_DIR.mkdir(parents=True, exist_ok=True)


def _format_param_value(value: Any) -> str:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value)
    return str(value)


def configure_mlflow(
    tracking_uri: str = TRACKING_URI,
    experiment_name: str = EXPERIMENT_NAME,
) -> str:
    """Configure persistent local MLflow tracking and ensure the experiment exists."""
    _ensure_storage_dirs()
    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            name=experiment_name,
            artifact_location=ARTIFACT_ROOT_DIR.resolve().as_uri(),
            tags={
                "project": "FairGuard AI",
                "framework": "Agentic Multimodal Financial Exploitation Detection",
            },
        )
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(experiment_name)
    return experiment_id


def log_model_training_run(
    run_name: str,
    model_type: str,
    dataset_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    dataset_info: Dict[str, Any],
    tags: Optional[Dict[str, str]] = None,
    joblib_model_path: Optional[Path] = None,
    report_path: Optional[Path] = None,
    sklearn_estimator: Any = None,
    sklearn_model_name: Optional[str] = None,
    skops_trusted_types: Optional[List[str]] = None,
    extra_notes: Optional[List[str]] = None,
    tracking_uri: str = TRACKING_URI,
    experiment_name: str = EXPERIMENT_NAME,
) -> Dict[str, Any]:
    """Log a complete, reproducible training run to the FairGuardAI MLflow experiment.

    Handles tracking errors gracefully and returns a status dictionary describing
    whether the run succeeded along with its run_id and experiment_id.
    """
    try:
        experiment_id = configure_mlflow(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
        )

        combined_tags = {
            "project": "FairGuard AI",
            "model_type": model_type,
            "dataset": dataset_name,
            "stage": "local_experiment",
        }
        if tags:
            combined_tags.update({k: str(v) for k, v in tags.items()})

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(combined_tags)

            # Log hyperparameters & configuration
            formatted_params = {
                key: _format_param_value(val)
                for key, val in params.items()
            }
            mlflow.log_params(formatted_params)

            # Log actual evaluation metrics only
            numeric_metrics = {
                key: float(val)
                for key, val in metrics.items()
                if isinstance(val, (int, float)) and not isinstance(val, bool)
            }
            mlflow.log_metrics(numeric_metrics)

            # Log structured dataset metadata as an artifact
            mlflow.log_dict(dataset_info, "metadata/dataset_info.json")

            if extra_notes:
                mlflow.log_dict({"notes": extra_notes}, "metadata/run_notes.json")

            # Log the production joblib artifact unchanged
            if joblib_model_path is not None:
                model_path = Path(joblib_model_path)
                if model_path.exists():
                    mlflow.log_artifact(str(model_path), artifact_path="joblib_model")
                else:
                    raise FileNotFoundError(f"Model artifact not found: {model_path}")

            # Log the evaluation metrics JSON report
            if report_path is not None:
                rpt_path = Path(report_path)
                if rpt_path.exists():
                    mlflow.log_artifact(str(rpt_path), artifact_path="reports")
                else:
                    raise FileNotFoundError(f"Report artifact not found: {rpt_path}")

            # Optionally log a compatible scikit-learn estimator using MLflow's sklearn flavor
            logged_sklearn_model = False
            sklearn_error = None
            if sklearn_estimator is not None and sklearn_model_name:
                try:
                    log_kwargs: Dict[str, Any] = {
                        "sk_model": sklearn_estimator,
                        "name": sklearn_model_name,
                    }
                    if skops_trusted_types:
                        log_kwargs["skops_trusted_types"] = skops_trusted_types
                    mlflow.sklearn.log_model(**log_kwargs)
                    logged_sklearn_model = True
                except (MlflowException, OSError, ValueError, TypeError) as sk_exc:
                    sklearn_error = str(sk_exc)
                    mlflow.set_tag("sklearn_log_model_error", sklearn_error[:240])
                    print(
                        f"[MLflow Warning] sklearn.log_model skipped for '{run_name}': {sk_exc}"
                    )

            return {
                "ok": True,
                "tracking_uri": tracking_uri,
                "experiment_name": experiment_name,
                "experiment_id": experiment_id,
                "run_id": run.info.run_id,
                "run_name": run_name,
                "logged_sklearn_model": logged_sklearn_model,
                "sklearn_error": sklearn_error,
                "error": None,
            }

    except (MlflowException, OSError, ValueError, FileNotFoundError) as exc:
        print(f"[MLflow Warning] Tracking failed for run '{run_name}': {exc}")
        return {
            "ok": False,
            "tracking_uri": tracking_uri,
            "experiment_name": experiment_name,
            "experiment_id": None,
            "run_id": None,
            "run_name": run_name,
            "logged_sklearn_model": False,
            "error": str(exc),
        }


def get_experiment_runs(
    tracking_uri: str = TRACKING_URI,
    experiment_name: str = EXPERIMENT_NAME,
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Read persisted runs from the FairGuardAI experiment for comparison."""
    try:
        mlflow.set_tracking_uri(tracking_uri)
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            return None, []

        runs_df = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
        )
        return experiment.experiment_id, runs_df.to_dict(orient="records")
    except (MlflowException, OSError) as exc:
        print(f"[MLflow Warning] Could not read experiment runs: {exc}")
        return None, []
