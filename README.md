# Air Traffic ASR

Start MLflow from the repository root:

```bash
docker compose -f docker/mlflow/docker-compose.yaml up --build -d
```

Open [http://localhost:5000](http://localhost:5000). Stop it with:

```bash
docker compose -f docker/mlflow/docker-compose.yaml down
```

Train and name a LoRA run:

```bash
uv run asr train -c configs/whisper_lora.yaml --run-name whisper-lora-r8
```

Continue that run after increasing `training.epochs` in the config:

```bash
uv run asr train -c configs/whisper_lora.yaml --run-name whisper-lora-r8 --resume
```

Resume creates a linked run. Use the `run_name` shown in its training results
with `asr evaluate`.

Each run retains its best and latest adapters, latest checkpoint, and history.

Run zero-shot or prompted evaluation without a run name:

```bash
uv run asr evaluate -c configs/whisper_zeroshot.yaml
uv run asr evaluate -c configs/whisper_fewshot.yaml
```

MLflow uses `http://localhost:5000` by default. Set `MLFLOW_TRACKING_URI` to
use another server. Runs and artifacts are stored in MLflow.

### Track runs locally without an MLflow server

From the repository root, use the Docker Compose data directory for local
tracking without Docker:

```bash
mkdir -p docker/mlflow/mlflow-data
export MLFLOW_TRACKING_URI="sqlite:///$PWD/docker/mlflow/mlflow-data/mlflow.db"

uv run asr train -c configs/whisper_lora.yaml --run-name whisper-lora-offline
```

Docker Compose later opens the same database; the SQLite URI is only needed for
host commands. New experiments created this way store artifacts in
`docker/mlflow/mlflow-data/artifacts`, so that directory can be transferred
alongside the database. On container startup, the stored host paths for these
experiments are relocated to `/mlflow/artifacts`; the container reads the same
files through the `/mlflow` volume. The original database is backed up as
`mlflow.db.pre-artifact-relocation` before the path metadata is changed.

Experiments created before the explicit artifact location was added keep their
original artifact location and are not relocated automatically. Their
corresponding artifact files must also be copied into
`docker/mlflow/mlflow-data/artifacts` before they can be read by the container.
