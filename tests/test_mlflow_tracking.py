import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlflow
import yaml
from mlflow.tracking import MlflowClient

from asr.config.loader import load_config
from asr.tracking import (
    TRAINING_RUN_TYPE,
    create_tracking_client,
    flatten_config_params,
    resolve_training_run,
)


def _run(run_id, name, run_type=TRAINING_RUN_TYPE):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, run_name=name),
        data=SimpleNamespace(tags={"asr.run_type": run_type}),
    )


class FakePage:
    def __init__(self, runs, token):
        self.runs = runs
        self.token = token

    def __iter__(self):
        return iter(self.runs)


class FakeClient:
    def __init__(self, pages):
        self.pages = pages
        self.calls = 0

    def search_runs(self, **kwargs):
        page = self.pages[self.calls]
        self.calls += 1
        return FakePage(*page)


class MlflowTrackingTests(unittest.TestCase):
    def test_resolves_exact_training_run_name_across_pages(self):
        client = FakeClient(
            [
                ([_run("eval", "model-a", "evaluation")], "next"),
                ([_run("train", "model-a")], None),
            ]
        )

        run = resolve_training_run(client, "experiment", "model-a")

        self.assertEqual(run.info.run_id, "train")
        self.assertEqual(client.calls, 2)

    def test_rejects_missing_or_ambiguous_names(self):
        with self.assertRaisesRegex(LookupError, "No training run"):
            resolve_training_run(
                FakeClient([([], None)]),
                "experiment",
                "missing",
            )

        with self.assertRaisesRegex(LookupError, "Multiple training runs"):
            resolve_training_run(
                FakeClient(
                    [
                        (
                            [_run("first", "duplicate"), _run("second", "duplicate")],
                            None,
                        )
                    ]
                ),
                "experiment",
                "duplicate",
            )

    def test_flattens_scalar_config_without_local_paths_or_prompts(self):
        params = flatten_config_params(
            {
                "experiment": {"name": "whisper", "output_dir": "results"},
                "model": {
                    "adapter": {"path": "/tmp/adapter", "r": 8},
                    "prompt": "long prompt",
                },
            }
        )

        self.assertEqual(params["experiment.name"], "whisper")
        self.assertEqual(params["model.adapter.r"], "8")
        self.assertNotIn("experiment.output_dir", params)
        self.assertNotIn("model.adapter.path", params)
        self.assertNotIn("model.prompt", params)

    def test_loads_tracking_uri_from_environment(self):
        config_data = {
            "experiment": {"name": "tracking-test"},
            "model": {"type": "whisper", "name": "base"},
            "data": {"train": [], "validation": [], "test": []},
        }
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(config_data),
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"MLFLOW_TRACKING_URI": "http://tracking:5000"},
            ):
                config = load_config(config_path)
        self.assertEqual(config.experiment.tracking_uri, "http://tracking:5000")
        self.assertEqual(config.experiment.tracking_uri, "http://tracking:5000")

    def test_uses_run_names_with_sqlite_tracking_store(self):
        with tempfile.TemporaryDirectory() as directory:
            tracking_uri = f"sqlite:///{Path(directory) / 'mlflow.db'}"
            mlflow.set_tracking_uri(tracking_uri)
            MlflowClient(tracking_uri=tracking_uri).create_experiment(
                "tracking-integration",
                artifact_location=Path(directory, "artifacts").as_uri(),
            )
            client, experiment_id = create_tracking_client(
                tracking_uri,
                "tracking-integration",
            )
            created = client.create_run(
                experiment_id,
                tags={
                    "mlflow.runName": "adapter-one",
                    "asr.run_type": TRAINING_RUN_TYPE,
                },
            )
            with mlflow.start_run(run_id=created.info.run_id):
                mlflow.log_metric("train_loss", 0.5)

            resolved = resolve_training_run(
                client,
                experiment_id,
                "adapter-one",
            )

        self.assertEqual(resolved.info.run_id, created.info.run_id)

    def test_new_sqlite_experiment_uses_docker_artifact_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            tracking_uri = f"sqlite:///{Path(directory) / 'mlflow.db'}"
            artifact_root = Path(directory) / "artifacts"
            with patch("asr.tracking.LOCAL_ARTIFACT_ROOT", artifact_root):
                client, experiment_id = create_tracking_client(tracking_uri, "local-artifact-path-test")

            experiment = client.get_experiment(experiment_id)

        self.assertEqual(experiment.artifact_location, artifact_root.as_uri())


if __name__ == "__main__":
    unittest.main()
