from dataclasses import dataclass, field
import os
from typing import Any


@dataclass
class ExperimentConfig:
    name: str
    seed: int = 42
    tracking_uri: str = field(
        default_factory=lambda: os.environ.get(
            "MLFLOW_TRACKING_URI",
            "http://localhost:5000",
        )
    )


@dataclass
class AdapterConfig:
    method: str = "lora"
    path: str | None = None

    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )


@dataclass
class ModelConfig:
    type: str
    name: str
    adapter: AdapterConfig | None = None
    prompt: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetConfig:
    name: str
    split: str
    fraction: float = 1.0


@dataclass
class DataConfig:
    sampling_rate: int = 16000
    
    train: list[DatasetConfig] = field(default_factory=list)
    validation: list[DatasetConfig] = field(default_factory=list)
    test: list[DatasetConfig] = field(default_factory=list)


@dataclass
class RuntimeConfig:
    batch_size: int = 8
    num_workers: int = 0
    pin_memory: bool = True


@dataclass
class TrainingConfig:
    epochs: int = 5
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 0
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    save_every_epoch: bool = True


@dataclass
class ASRConfig:
    experiment: ExperimentConfig
    model: ModelConfig
    data: DataConfig
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
