from __future__ import annotations
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import copy
import json
import platform
import random
import subprocess
import tempfile
from typing import Any
import mlflow
import numpy as np
import torch
import transformers
import yaml
from asr.config.schema import ASRConfig
from asr.data.factory import create_datasets
from asr.data.loader import create_dataloader
from asr.evaluation.evaluator import ASREvaluator
from asr.models.factory import create_model
from asr.tracking import BEST_ADAPTER_TAG, EVALUATION_RUN_TYPE, RUN_TYPE_TAG, create_tracking_client, flatten_config_params, resolve_training_run


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _get_git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

def save_environment(output_dir: Path) -> None:
    environment = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "git_commit": _get_git_commit(),
    }

    with (output_dir / "environment.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(environment, file, indent=2)


def _config_payload(config: ASRConfig) -> dict[str, Any]:
    payload = asdict(config)
    adapter = payload["model"].get("adapter")
    if adapter is not None:
        adapter["path"] = None
    return payload


def _write_config(config: ASRConfig, path: Path) -> None:
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            _config_payload(config),
            file,
            sort_keys=False,
            allow_unicode=True,
        )


def _new_evaluation_run_name(
    experiment_name: str,
    source_run_name: str | None,
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if source_run_name:
        return f"evaluation-{source_run_name}-{timestamp}"
    return f"evaluation-{experiment_name}-{timestamp}"


def run_evaluation(
    config: ASRConfig,
    run_name: str | None = None,
) -> dict[str, Any]:
    config = copy.deepcopy(config)
    set_seed(config.experiment.seed)
    client, experiment_id = create_tracking_client(
        tracking_uri=config.experiment.tracking_uri,
        experiment_name=config.experiment.name,
    )

    source_run = None
    adapter_path = None
    adapter_artifact = None
    if config.model.adapter is not None:
        if not run_name:
            raise ValueError("A training run name is required when evaluating an adapter")
        source_run = resolve_training_run(client, experiment_id, run_name)
        if source_run.info.status != "FINISHED":
            raise RuntimeError(f"Training run {run_name!r} is not complete (status: {source_run.info.status})")
        adapter_artifact = source_run.data.tags.get(BEST_ADAPTER_TAG)
        if not adapter_artifact:
            raise FileNotFoundError(f"Training run {run_name!r} has no saved best adapter.")
        adapter_path = client.download_artifacts(source_run.info.run_id, adapter_artifact)
        if not (Path(adapter_path) / "adapter_config.json").is_file():
            raise FileNotFoundError(f"MLflow adapter artifact for run {run_name!r} is incomplete.")
        config.model.adapter.path = adapter_path
    elif run_name:
        raise ValueError("A run name can only be used when the evaluation config has an adapter.")

    if not config.data.test:
        raise ValueError("No test datasets configured. Please define data.test in your YAML config.")

    evaluation_run_name = _new_evaluation_run_name(
        config.experiment.name,
        source_run.info.run_name if source_run is not None else None,
    )
    run_tags = {
        "mlflow.runName": evaluation_run_name,
        RUN_TYPE_TAG: EVALUATION_RUN_TYPE,
    }
    if source_run is not None:
        run_tags["asr.source_run_id"] = source_run.info.run_id
        run_tags["asr.source_run_name"] = source_run.info.run_name
        run_tags["asr.source_adapter_artifact"] = adapter_artifact
    evaluation_run = client.create_run(experiment_id, tags=run_tags)

    with mlflow.start_run(run_id=evaluation_run.info.run_id):
        with tempfile.TemporaryDirectory(prefix="asr-mlflow-evaluate-") as temp_dir:
            workspace = Path(temp_dir)
            # store reproduction stuff and environment in tmp dir for mlflow log artifact # TODO might move this to log_params instead
            config_path = workspace / "config.yaml"
            _write_config(config, config_path)
            save_environment(workspace)

            mlflow.log_params(flatten_config_params(asdict(config)))
            mlflow.log_artifact(str(config_path), "metadata")
            mlflow.log_artifact(str(workspace / "environment.json"), "metadata")
            #if source_run is not None:
            #    mlflow.set_tag("asr.source_run_id", source_run.info.run_id)
            #    mlflow.set_tag("asr.source_run_name", source_run.info.run_name)

            datasets = create_datasets(config.data, seed=config.experiment.seed)
            test_dataset = datasets["test"]
            if test_dataset is None:
                raise ValueError("Test dataset is none, this should not happen in any case") # should get caught by if not config.data.test earlier

            dataloader = create_dataloader(
                test_dataset,
                batch_size=config.runtime.batch_size,
                shuffle=False,
                num_workers=config.runtime.num_workers,
                pin_memory=config.runtime.pin_memory,
            )
            model = create_model(config.model)
            evaluator = ASREvaluator(model)
            output_dir = workspace / "evaluation"

            metrics = evaluator.evaluate(dataloader, output_dir=output_dir)
            mlflow.log_metrics(metrics)
            mlflow.log_artifacts(str(output_dir), "evaluation")

    return metrics
