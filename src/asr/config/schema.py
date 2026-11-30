from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExperimentConfig:
    name: str
    seed: int = 42
    output_dir: str = "results"


@dataclass
class ModelConfig:
    type: str
    name: str
    adapter: str | None = None
    prompt: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetConfig:
    name: str
    split: str = "test"


@dataclass
class DataConfig:
    datasets: list[DatasetConfig]
    sampling_rate: int = 16000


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


@dataclass
class ASRConfig:
    experiment: ExperimentConfig
    model: ModelConfig
    data: DataConfig
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
