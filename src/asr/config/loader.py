from pathlib import Path
from typing import Any

import yaml

from asr.config.schema import (
    ASRConfig,
    ExperimentConfig,
    AdapterConfig,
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
    
    data_raw = raw["data"]

    data_config = DataConfig(
        sampling_rate=data_raw.get("sampling_rate", 16000),

        train=[
            DatasetConfig(**dataset)
            for dataset in data_raw.get("train", [])
        ],

        validation=[
            DatasetConfig(**dataset)
            for dataset in data_raw.get("validation", [])
        ],

        test=[
            DatasetConfig(**dataset)
            for dataset in data_raw.get("test", [])
        ],
    )
    
    model_raw = raw["model"]

    adapter_raw = model_raw.get("adapter")

    adapter_config = (
        AdapterConfig(**adapter_raw)
        if adapter_raw is not None
        else None
    )
    
    model_config = ModelConfig(
        type=model_raw["type"],
        name=model_raw["name"],
        adapter=adapter_config,
        prompt=model_raw.get("prompt"),
        params=model_raw.get("params", {}),
    )
    return ASRConfig(
        experiment=ExperimentConfig(**raw["experiment"]),
        model=model_config,
        data=data_config,
        runtime=RuntimeConfig(**raw.get("runtime", {})),
        training=TrainingConfig(**raw.get("training", {})),
    )
