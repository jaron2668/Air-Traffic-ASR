import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mlflow.tracking import MlflowClient


RELOCATION_SCRIPT = Path(__file__).resolve().parents[1] / "docker" / "mlflow" / "relocate_artifact_paths.py"


class MlflowArtifactRelocationTests(unittest.TestCase):
    def test_relocates_local_sqlite_experiment_artifacts_for_container(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database_path = root / "mlflow.db"
            source_artifact_root = root / "gpu-workspace" / "docker/mlflow/mlflow-data/artifacts"
            container_artifact_root = root / "container-artifacts"
            container_artifact_root.mkdir()
            tracking_uri = f"sqlite:///{database_path}"

            client = MlflowClient(tracking_uri=tracking_uri)
            experiment_id = client.create_experiment(
                "portable-artifact-path-test",
                artifact_location=source_artifact_root.as_uri(),
            )
            run = client.create_run(experiment_id)
            artifact_file = container_artifact_root / run.info.run_id / "artifacts/example.txt"
            artifact_file.parent.mkdir(parents=True)
            artifact_file.write_text("portable", encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    str(RELOCATION_SCRIPT),
                    "--database-path",
                    str(database_path),
                    "--artifact-root",
                    str(container_artifact_root),
                    "--relocate-only",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            experiment = client.get_experiment(experiment_id)
            relocated_run = client.get_run(run.info.run_id)
            downloaded = Path(client.download_artifacts(run.info.run_id, "example.txt"))

            self.assertEqual(experiment.artifact_location, container_artifact_root.as_uri())
            self.assertEqual(relocated_run.info.artifact_uri, (container_artifact_root / run.info.run_id / "artifacts").as_uri())
            self.assertEqual(downloaded.read_text(encoding="utf-8"), "portable")
            self.assertTrue(database_path.with_suffix(".db.pre-artifact-relocation").is_file())


if __name__ == "__main__":
    unittest.main()
