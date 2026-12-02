from asr.models.base import ASRModel
from asr.models.whisper import WhisperConfig, WhisperModel
from asr.config.schema import ModelConfig


def create_model(config: ModelConfig, training: bool = False) -> ASRModel:
    if config.type == "whisper":
        model_config = WhisperConfig(
            model_name=config.name,
            adapter=config.adapter,
            prompt=config.prompt,
            **config.params,
        )
        return WhisperModel(model_config, training=training)
    raise ValueError(f"Unknown model type: {config.type}")