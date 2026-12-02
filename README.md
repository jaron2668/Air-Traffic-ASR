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

Evaluate its best adapter:

```bash
uv run asr evaluate -c configs/whisper_lora.yaml --run-name whisper-lora-r8
```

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
host commands. Artifacts must also be stored under `docker/mlflow/mlflow-data`
with a location accessible inside the container for them to appear in its UI.
