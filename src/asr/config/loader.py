from pathlib import Path
from typing import Any

import yaml

from asr.config.schema import (
    ASRConfig,
    ExperimentConfig,
    ModelConfig,
    DatasetConfig,
    DataConfig,
    RuntimeConfig,
    TrainingConfig,
)


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
) -> ASRConfig:

    # load base YAML config
    with Path(path).open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    # apply cli overrides
    for override in overrides or []:
        key, value = override.split("=", 1)
        keys = key.split(".")

        current = raw
        for part in keys[:-1]:
            current = current[part]

        current[keys[-1]] = yaml.safe_load(value)

    # create config objects
    return ASRConfig(
        experiment=ExperimentConfig(**raw["experiment"]),
        model=ModelConfig(**raw["model"]),
        data=DataConfig(
            datasets=[
                DatasetConfig(**dataset)
                for dataset in raw["data"]["datasets"]
            ],
            sampling_rate=raw["data"].get("sampling_rate", 16000),
        ),
        runtime=RuntimeConfig(**raw.get("runtime", {})),
        training=TrainingConfig(**raw.get("training", {})),
    )
