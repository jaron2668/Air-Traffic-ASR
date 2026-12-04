from __future__ import annotations
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import copy
import json
import shutil
import tempfile
from typing import Any
import mlflow
import yaml
from asr.config.schema import ASRConfig
from asr.data.factory import create_datasets
from asr.data.loader import create_dataloader
from asr.evaluation.runner import save_environment, set_seed
from asr.models.factory import create_model
from asr.training.trainer import ASRTrainer
from asr.tracking import (
    BEST_ADAPTER_ARTIFACT,
    BEST_ADAPTER_TAG,
    LATEST_ADAPTER_ARTIFACT,
    LATEST_ADAPTER_TAG,
    LATEST_CHECKPOINT_ARTIFACT,
    LATEST_CHECKPOINT_TAG,
    RUN_TYPE_TAG,
    TRAINING_RUN_TYPE,
    create_tracking_client,
    ensure_run_name_available,
    flatten_config_params,
    resolve_training_run,
)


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


def _resume_config(config: ASRConfig) -> dict[str, Any]:
    payload = _config_payload(config)
    payload["experiment"].pop("tracking_uri", None)
    payload["training"].pop("epochs", None)
    return payload


def _validate_resume_config(config: ASRConfig, saved_config_path: str) -> None:
    with Path(saved_config_path).open("r", encoding="utf-8") as file:
        saved_config = yaml.safe_load(file)

    del saved_config["experiment"]["tracking_uri"]
    del saved_config["training"]["epochs"]
    if saved_config != _resume_config(config):
        raise ValueError(
            "The resume configuration differs from the original training "
            "configuration. Keep the model, adapter, data, and training "
            "settings unchanged; only training.epochs may be increased."
        )


def _default_run_name(experiment_name: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{experiment_name}-{timestamp}"


def _continuation_run_name(source_run_name: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{source_run_name}-resume-{timestamp}"


def run_training(
    config: ASRConfig,
    run_name: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    config = copy.deepcopy(config)
    if config.model.adapter is None:
        raise ValueError("Training currently requires an adapter configuration")

    set_seed(config.experiment.seed)
    client, experiment_id = create_tracking_client(
        config.experiment.tracking_uri,
        config.experiment.name,
    )

    source_run = None
    if resume:
        if not run_name:
            raise ValueError("A run name is required when resuming training.")
        source_run = resolve_training_run(client, experiment_id, run_name)
        if source_run.info.status == "RUNNING":
            raise RuntimeError(
                f"Training run {run_name!r} is already running."
            )
        saved_config_path = client.download_artifacts(
            source_run.info.run_id,
            "metadata/config.yaml",
        )
        _validate_resume_config(config, saved_config_path)
        checkpoint_artifact = source_run.data.tags.get(
            LATEST_CHECKPOINT_TAG
        )
        adapter_artifact = source_run.data.tags.get(BEST_ADAPTER_TAG)
        if not checkpoint_artifact:
            raise FileNotFoundError(
                f"Training run {run_name!r} has no saved checkpoint."
            )
        if not adapter_artifact:
            raise FileNotFoundError(
                f"Training run {run_name!r} has no saved best adapter."
            )
        checkpoint_source = client.download_artifacts(
            source_run.info.run_id,
            checkpoint_artifact,
        )
        adapter_source = client.download_artifacts(
            source_run.info.run_id,
            adapter_artifact,
        )
        source_run_name = source_run.info.run_name
        run_name = _continuation_run_name(source_run_name)
        ensure_run_name_available(client, experiment_id, run_name)
        training_run = client.create_run(
            experiment_id,
            tags={
                "mlflow.runName": run_name,
                RUN_TYPE_TAG: TRAINING_RUN_TYPE,
                "asr.source_run_id": source_run.info.run_id,
                "asr.source_run_name": source_run_name,
            },
        )
    else:
        run_name = run_name or _default_run_name(config.experiment.name)
        ensure_run_name_available(client, experiment_id, run_name)
        training_run = client.create_run(
            experiment_id,
            tags={
                "mlflow.runName": run_name,
                RUN_TYPE_TAG: TRAINING_RUN_TYPE,
            },
        )
        checkpoint_source = None
        adapter_source = None

    mlflow_run_id = training_run.info.run_id
    with mlflow.start_run(run_id=mlflow_run_id):
        mlflow.set_tag(RUN_TYPE_TAG, TRAINING_RUN_TYPE)
        mlflow.set_tag("asr.model_type", config.model.type)
        mlflow.set_tag("asr.base_model", config.model.name)

        with tempfile.TemporaryDirectory(prefix="asr-mlflow-train-") as temp_dir:
            workspace = Path(temp_dir)
            checkpoint_dir = workspace / "checkpoints"
            adapter_dir = workspace / "adapter"
            latest_adapter_dir = workspace / "latest_adapter"
            checkpoint_dir.mkdir()

            if adapter_source is not None:
                shutil.copytree(adapter_source, adapter_dir)
                config.model.adapter.path = str(adapter_dir)

            datasets = create_datasets(
                config.data,
                seed=config.experiment.seed,
            )
            train_dataset = datasets["train"]
            validation_dataset = datasets["validation"]
            if train_dataset is None:
                raise ValueError("Training dataset is required.")
            if validation_dataset is None:
                raise ValueError("Validation dataset is required.")

            train_loader = create_dataloader(
                train_dataset,
                batch_size=config.runtime.batch_size,
                shuffle=True,
                num_workers=config.runtime.num_workers,
                pin_memory=config.runtime.pin_memory,
            )
            validation_loader = create_dataloader(
                validation_dataset,
                batch_size=config.runtime.batch_size,
                shuffle=False,
                num_workers=config.runtime.num_workers,
                pin_memory=config.runtime.pin_memory,
            )
            model = create_model(config.model, training=True)
            trainer = ASRTrainer(
                model=model,
                train_loader=train_loader,
                validation_loader=validation_loader,
                config=config.training,
                output_dir=checkpoint_dir,
                adapter_output_path=adapter_dir,
                latest_adapter_output_path=latest_adapter_dir,
            )

            start_epoch = 0
            if checkpoint_source is not None:
                checkpoint_path = checkpoint_dir / "last_checkpoint.pt"
                shutil.copy2(checkpoint_source, checkpoint_path)
                start_epoch = trainer.load_checkpoint(checkpoint_path)
                if start_epoch >= config.training.epochs:
                    raise ValueError(
                        f"Source run {source_run_name!r} has completed "
                        f"{start_epoch} epochs; "
                        "increase training.epochs to continue."
                    )
                model.save_adapter(latest_adapter_dir)

            config_path = workspace / "config.yaml"
            environment_path = workspace / "environment.json"
            _write_config(config, config_path)
            save_environment(workspace)
            mlflow.log_params(flatten_config_params(asdict(config)))
            mlflow.log_artifact(config_path, "metadata")
            mlflow.log_artifact(environment_path, "metadata")
            mlflow.set_tag("asr.start_epoch", str(start_epoch))

            if resume:
                mlflow.log_artifacts(adapter_dir, BEST_ADAPTER_ARTIFACT)
                mlflow.set_tag(BEST_ADAPTER_TAG, BEST_ADAPTER_ARTIFACT)
                mlflow.log_artifacts(latest_adapter_dir, LATEST_ADAPTER_ARTIFACT)
                mlflow.set_tag(LATEST_ADAPTER_TAG, LATEST_ADAPTER_ARTIFACT)
                mlflow.log_artifact(checkpoint_dir / "last_checkpoint.pt", "checkpoints")
                mlflow.set_tag(LATEST_CHECKPOINT_TAG, LATEST_CHECKPOINT_ARTIFACT)
                history_path = checkpoint_dir / "training_history.json"
                with history_path.open("w", encoding="utf-8") as file:
                    json.dump(trainer.history, file, indent=2)
                mlflow.log_artifact(history_path, "metadata")

            def log_epoch(
                epoch: int,
                epoch_metrics: dict[str, int | float],
                is_best: bool,
            ) -> None:
                mlflow.log_metrics(
                    {
                        "train_loss": float(epoch_metrics["train_loss"]),
                        "validation_loss": float(
                            epoch_metrics["validation_loss"]
                        ),
                        "learning_rate": float(epoch_metrics["learning_rate"]),
                    },
                    step=epoch,
                )

                mlflow.log_artifact(checkpoint_dir / "last_checkpoint.pt", "checkpoints")
                client.set_tag(mlflow_run_id, LATEST_CHECKPOINT_TAG, LATEST_CHECKPOINT_ARTIFACT)
                mlflow.log_artifact(
                    checkpoint_dir / "training_history.json",
                    "metadata",
                )
                mlflow.log_artifacts(latest_adapter_dir, LATEST_ADAPTER_ARTIFACT)
                client.set_tag(mlflow_run_id, LATEST_ADAPTER_TAG, LATEST_ADAPTER_ARTIFACT)
                if is_best:
                    mlflow.log_artifacts(adapter_dir, BEST_ADAPTER_ARTIFACT)
                    client.set_tag(mlflow_run_id, BEST_ADAPTER_TAG, BEST_ADAPTER_ARTIFACT)
                    mlflow.log_metric(
                        "best_validation_loss",
                        float(epoch_metrics["validation_loss"]),
                        step=epoch,
                    )

            metrics = trainer.train(
                start_epoch=start_epoch,
                on_epoch_end=log_epoch,
            )
            if not (adapter_dir / "adapter_config.json").is_file():
                raise RuntimeError(
                    "Training completed without saving a best LoRA adapter."
                )
            metrics["start_epoch"] = start_epoch
            metrics["new_epochs"] = metrics["epochs_completed"] - start_epoch
            mlflow.log_metrics(
                {
                    "epochs_completed": float(metrics["epochs_completed"]),
                    "new_epochs": float(metrics["new_epochs"]),
                },
                step=int(metrics["epochs_completed"]),
            )
            metrics["run_name"] = run_name
            metrics["run_id"] = mlflow_run_id
            if source_run is not None:
                metrics["source_run_id"] = source_run.info.run_id
                metrics["source_run_name"] = source_run.info.run_name
            return metrics
