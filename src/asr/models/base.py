from torch import nn
from abc import ABC, abstractmethod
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