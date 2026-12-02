from torch import nn
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
import numpy as np

class ASRModel(nn.Module, ABC):
    
    @abstractmethod
    def forward(self, batch: dict[str, Any]) -> Any:
        """Forward pass for training"""
        pass
    
    @abstractmethod
    def transcribe(self, audio_batch: list[np.ndarray], **kwargs) -> list[str]:
        """Generate text predictions from audio"""
        pass
    
    @abstractmethod
    def prepare_training_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Prepare a batch for model-specific training."""
        pass
    
    @abstractmethod
    def save_adapter(self, output_path: Path | None = None) -> None:
        """Save the trained model adapter."""
        pass