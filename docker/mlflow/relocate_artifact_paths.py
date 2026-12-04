import argparse
import os
import sqlite3
from pathlib import Path
from urllib.parse import unquote, urlsplit


LOCAL_ARTIFACT_SUFFIX = Path("docker/mlflow/mlflow-data/artifacts")


def _local_path(uri: str) -> Path | None:
    parsed = urlsplit(uri)
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        return None
    return Path(unquote(parsed.path))


def relocate_artifact_paths(database_path: Path, artifact_root: Path) -> int:
    target_uri = artifact_root.as_uri()
    connection = sqlite3.connect(database_path)
    try:
        experiments = connection.execute(
            "SELECT experiment_id, artifact_location FROM experiments"
        ).fetchall()
        relocations: list[tuple[int, Path]] = []
        for experiment_id, artifact_location in experiments:
            source_root = _local_path(artifact_location)
            if source_root is None or source_root.parts[-len(LOCAL_ARTIFACT_SUFFIX.parts):] != LOCAL_ARTIFACT_SUFFIX.parts:
                continue
            if source_root.as_uri() != target_uri:
                relocations.append((experiment_id, source_root))

        if not relocations:
            return 0

        if not artifact_root.is_dir():
            raise FileNotFoundError(f"MLflow artifact directory does not exist: {artifact_root}")

        backup_path = database_path.with_suffix(f"{database_path.suffix}.pre-artifact-relocation")
        if not backup_path.exists():
            backup_connection = sqlite3.connect(backup_path)
            try:
                connection.backup(backup_connection)
            finally:
                backup_connection.close()

        connection.execute("BEGIN IMMEDIATE")
        for experiment_id, source_root in relocations:
            connection.execute(
                "UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
                (target_uri, experiment_id),
            )
            runs = connection.execute(
                "SELECT run_uuid, artifact_uri FROM runs WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchall()
            for run_id, artifact_uri in runs:
                run_path = _local_path(artifact_uri)
                if run_path is None:
                    continue
                try:
                    relative_path = run_path.relative_to(source_root)
                except ValueError:
                    continue
                connection.execute(
                    "UPDATE runs SET artifact_uri = ? WHERE run_uuid = ?",
                    ((artifact_root / relative_path).as_uri(), run_id),
                )
        connection.commit()
        return len(relocations)
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-path", type=Path, default=Path("/mlflow/mlflow.db"))
    parser.add_argument("--artifact-root", type=Path, default=Path("/mlflow/artifacts"))
    parser.add_argument("--relocate-only", action="store_true")
    args, command = parser.parse_known_args()

    relocated = relocate_artifact_paths(args.database_path, args.artifact_root)
    if relocated:
        print(f"Relocated artifact paths for {relocated} MLflow experiment(s).")
    if args.relocate_only:
        return
    if not command:
        parser.error("an MLflow server command is required")
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
