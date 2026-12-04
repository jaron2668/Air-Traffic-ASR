import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from mlflow.tracking import MlflowClient
import mlflow

from asr.config.schema import (
    ASRConfig,
    AdapterConfig,
    DataConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    RuntimeConfig,
    TrainingConfig,
)
from asr.evaluation.runner import run_evaluation
from asr.models.base import ASRModel
from asr.tracking import (
    BEST_ADAPTER_TAG,
    LATEST_ADAPTER_TAG,
    LATEST_CHECKPOINT_TAG,
    create_tracking_client,
)
from asr.training.runner import run_training


class FakeModel(ASRModel):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0]))

    def forward(self, batch):
        return SimpleNamespace(loss=self.weight.square().mean())

    def transcribe(self, audio_batch, **kwargs):
        return ["cleared for takeoff"] * len(audio_batch)

    def prepare_training_batch(self, batch):
        return batch

    def save_adapter(self, output_path=None):
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "adapter_config.json").write_text(
            "{}",
            encoding="utf-8",
        )


def _config(tracking_uri):
    return ASRConfig(
        experiment=ExperimentConfig(
            name="mlflow-runner-test",
            tracking_uri=tracking_uri,
        ),
        model=ModelConfig(
            type="whisper",
            name="fake-base-model",
            adapter=AdapterConfig(),
        ),
        data=DataConfig(
            train=[DatasetConfig("fake", "train")],
            validation=[DatasetConfig("fake", "validation")],
            test=[DatasetConfig("fake", "test")],
        ),
        runtime=RuntimeConfig(
            batch_size=1,
            num_workers=0,
            pin_memory=False,
        ),
        training=TrainingConfig(
            epochs=1,
            learning_rate=0.01,
            weight_decay=0.0,
            warmup_steps=0,
            gradient_accumulation_steps=1,
            max_grad_norm=1.0,
        ),
    )


def test_training_resume_and_evaluation_use_mlflow_artifacts():
    sample = SimpleNamespace(
        id="sample-1",
        text="cleared for takeoff",
        dataset="fake",
        metadata={},
    )
    batch = {
        "audio": [np.zeros(16000, dtype=np.float32)],
        "samples": [sample],
    }
    datasets = {
        "train": [sample],
        "validation": [sample],
        "test": [sample],
    }

    with tempfile.TemporaryDirectory() as directory:
        tracking_uri = f"sqlite:///{Path(directory) / 'mlflow.db'}"
        mlflow.set_tracking_uri(tracking_uri)
        MlflowClient(tracking_uri=tracking_uri).create_experiment(
            "mlflow-runner-test",
            artifact_location=Path(directory, "artifacts").as_uri(),
        )
        config = _config(tracking_uri)
        with (
            patch(
                "asr.training.runner.create_datasets",
                return_value=datasets,
            ),
            patch(
                "asr.training.runner.create_dataloader",
                return_value=[batch],
            ),
            patch(
                "asr.training.runner.create_model",
                side_effect=lambda *args, **kwargs: FakeModel(),
            ),
        ):
            initial_metrics = run_training(config, run_name="named-adapter")

            config.training.epochs = 2
            with patch(
                "asr.training.trainer.ASRTrainer.validate",
                return_value=2.0,
            ):
                resumed_metrics = run_training(
                    config,
                    run_name="named-adapter",
                    resume=True,
                )

        client, experiment_id = create_tracking_client(
            tracking_uri,
            config.experiment.name,
        )
        source_run = client.get_run(initial_metrics["run_id"])
        continuation_run = client.get_run(resumed_metrics["run_id"])
        checkpoint_artifact = continuation_run.data.tags[
            LATEST_CHECKPOINT_TAG
        ]
        adapter_artifact = continuation_run.data.tags[BEST_ADAPTER_TAG]
        latest_adapter_artifact = continuation_run.data.tags[
            LATEST_ADAPTER_TAG
        ]
        checkpoint_path = client.download_artifacts(
            continuation_run.info.run_id,
            checkpoint_artifact,
        )
        adapter_path = client.download_artifacts(
            continuation_run.info.run_id,
            adapter_artifact,
        )
        latest_adapter_path = client.download_artifacts(
            continuation_run.info.run_id,
            latest_adapter_artifact,
        )
        checkpoint_artifacts = client.list_artifacts(
            continuation_run.info.run_id,
            "checkpoints",
        )
        adapter_artifacts = client.list_artifacts(
            continuation_run.info.run_id,
            "adapters",
        )
        source_checkpoint_path = client.download_artifacts(
            source_run.info.run_id,
            source_run.data.tags[LATEST_CHECKPOINT_TAG],
        )
        source_history_path = client.download_artifacts(
            source_run.info.run_id,
            "metadata/training_history.json",
        )
        continuation_history_path = client.download_artifacts(
            continuation_run.info.run_id,
            "metadata/training_history.json",
        )
        source_history = json.loads(Path(source_history_path).read_text(encoding="utf-8"))
        continuation_history = json.loads(Path(continuation_history_path).read_text(encoding="utf-8"))

        with (
            patch(
                "asr.evaluation.runner.create_datasets",
                return_value=datasets,
            ),
            patch(
                "asr.evaluation.runner.create_dataloader",
                return_value=[batch],
            ),
            patch(
                "asr.evaluation.runner.create_model",
                side_effect=lambda *args, **kwargs: FakeModel(),
            ),
            patch(
                "asr.evaluation.runner.create_tracking_client",
                return_value=(client, experiment_id),
            ),
            patch.object(
                client,
                "download_artifacts",
                wraps=client.download_artifacts,
            ) as download_artifacts,
        ):
            evaluation_metrics = run_evaluation(
                config,
                run_name=resumed_metrics["run_name"],
            )
        assert download_artifacts.call_count == 1
        assert download_artifacts.call_args.args[1] == adapter_artifact

        evaluation_run = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string="tags.asr.run_type = 'evaluation'",
        )[0]
        metrics_path = client.download_artifacts(
            evaluation_run.info.run_id,
            "evaluation/metrics.json",
        )
        predictions_path = client.download_artifacts(
            evaluation_run.info.run_id,
            "evaluation/predictions.jsonl",
        )

    assert initial_metrics["epochs_completed"] == 1
    assert resumed_metrics["epochs_completed"] == 2
    assert resumed_metrics["start_epoch"] == 1
    assert resumed_metrics["new_epochs"] == 1
    assert resumed_metrics["source_run_id"] == initial_metrics["run_id"]
    assert resumed_metrics["run_id"] != initial_metrics["run_id"]
    assert resumed_metrics["run_name"] != "named-adapter"
    assert continuation_run.data.tags["asr.source_run_id"] == source_run.info.run_id
    assert continuation_run.data.tags["asr.source_run_name"] == "named-adapter"
    assert continuation_run.data.tags["asr.start_epoch"] == "1"
    assert continuation_run.data.params["training.epochs"] == "2"
    assert continuation_run.data.metrics["epochs_completed"] == 2.0
    assert continuation_run.data.metrics["new_epochs"] == 1.0
    assert Path(checkpoint_path).is_file()
    assert (Path(adapter_path) / "adapter_config.json").is_file()
    assert (Path(latest_adapter_path) / "adapter_config.json").is_file()
    assert [artifact.path for artifact in checkpoint_artifacts] == [
        "checkpoints/last_checkpoint.pt"
    ]
    assert {artifact.path for artifact in adapter_artifacts} == {
        "adapters/best",
        "adapters/latest",
    }
    assert Path(source_checkpoint_path).is_file()
    assert [row["epoch"] for row in source_history] == [1]
    assert [row["epoch"] for row in continuation_history] == [1, 2]
    assert evaluation_metrics["n_samples"] == 1
    assert json.loads(Path(metrics_path).read_text(encoding="utf-8"))[
        "n_samples"
    ] == 1
    assert Path(predictions_path).is_file()
    assert evaluation_run.data.tags["asr.source_run_name"] == resumed_metrics["run_name"]
    assert evaluation_run.data.tags["asr.source_run_id"] == resumed_metrics["run_id"]
    assert evaluation_run.data.tags["asr.source_adapter_artifact"] == adapter_artifact
