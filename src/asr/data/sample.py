from dataclasses import dataclass
import numpy as np

@dataclass
class ASRSample:
    id: str
    audio: np.ndarray
    sampling_rate: int
    text: str
    
    dataset: str
    duration: float 
    """duration in seconds"""
    
    metadata: dict