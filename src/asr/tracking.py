from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import mlflow
from mlflow.entities import Run
from mlflow.tracking import MlflowClient


LOCAL_ARTIFACT_ROOT = Path.cwd() / "docker" / "mlflow" / "mlflow-data" / "artifacts"
RUN_TYPE_TAG = "asr.run_type"
TRAINING_RUN_TYPE = "training"
EVALUATION_RUN_TYPE = "evaluation"
BEST_ADAPTER_TAG = "asr.best_adapter_artifact"
LATEST_ADAPTER_TAG = "asr.latest_adapter_artifact"
LATEST_CHECKPOINT_TAG = "asr.latest_checkpoint_artifact"
BEST_ADAPTER_ARTIFACT = "adapters/best"
LATEST_ADAPTER_ARTIFACT = "adapters/latest"
LATEST_CHECKPOINT_ARTIFACT = "checkpoints/last_checkpoint.pt"


def create_tracking_client(tracking_uri: str, experiment_name: str) -> tuple[MlflowClient, str]:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        create_experiment_kwargs = {}
        if urlparse(tracking_uri).scheme == "sqlite":
            LOCAL_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
            create_experiment_kwargs["artifact_location"] = LOCAL_ARTIFACT_ROOT.as_uri()
        experiment_id = client.create_experiment(experiment_name, **create_experiment_kwargs)
    else:
        experiment_id = experiment.experiment_id

    return client, experiment_id


def find_training_runs(
    client: MlflowClient,
    experiment_id: str,
    run_name: str,
) -> list[Run]:
    matches: list[Run] = []
    page_token = None

    while True:
        page = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.{RUN_TYPE_TAG} = '{TRAINING_RUN_TYPE}'",
            max_results=1000,
            page_token=page_token,
        )
        matches.extend(
            run
            for run in page
            if run.info.run_name == run_name
            and run.data.tags.get(RUN_TYPE_TAG) == TRAINING_RUN_TYPE
        )
        page_token = page.token
        if page_token is None:
            return matches


def resolve_training_run(
    client: MlflowClient,
    experiment_id: str,
    run_name: str,
) -> Run:
    matches = find_training_runs(client, experiment_id, run_name)
    if not matches:
        raise LookupError(f"No training run named {run_name!r} exists in this MLflow experiment.")
    if len(matches) > 1:
        run_ids = ", ".join(run.info.run_id for run in matches)
        raise LookupError(f"Multiple training runs are named {run_name!r}: {run_ids}. Choose a unique run name.")
    return matches[0]


def ensure_run_name_available(
    client: MlflowClient,
    experiment_id: str,
    run_name: str,
) -> None:
    matches = find_training_runs(client, experiment_id, run_name)
    if matches:
        raise ValueError(
            f"A training run named {run_name!r} already exists in this "
            "MLflow experiment. Choose another name or resume the existing run."
        )


def flatten_config_params(
    config: dict[str, Any],
    prefix: str = "",
) -> dict[str, str]:
    params: dict[str, str] = {}

    for key, value in config.items():
        if key in {"path", "prompt", "output_dir"}:
            continue

        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            params.update(flatten_config_params(value, name))
        elif value is None:
            continue
        elif isinstance(value, (str, int, float, bool)):
            text = str(value)
            if len(text) <= 500:
                params[name] = text
        else:
            params[name] = str(value)

    return params
