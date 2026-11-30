from asr.models.base import ASRModel
import torch
from torch import nn
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from typing import Any
import numpy as np
from dataclasses import dataclass

@dataclass
class WhisperConfig:
    model_name: str = "openai/whisper-large-v3-turbo"
    adapter: str | None = None
    prompt: str | None = None
    
    language: str = "en"
    task: str = "transcribe"
    
    num_beams: int = 1
    max_new_tokens: int = 128
    
    
    device: str = "auto"
    dtype: str = "auto"

class WhisperModel(ASRModel):
    
    def __init__(self, config: WhisperConfig):
        super().__init__()
        
        self.config = config
        
        # select device
        if config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)
        
        dtype_mapping = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        
        # select datatype
        if config.dtype == "auto":
            self.dtype = (torch.float16 if self.device.type == "cuda" else torch.float32)
        else:
            self.dtype = dtype_mapping[config.dtype]
        
        
        # load whisper
        self.processor = WhisperProcessor.from_pretrained(config.model_name)
        
        self.model = WhisperForConditionalGeneration.from_pretrained(config.model_name, torch_dtype=self.dtype)
        
        # load LoRA
        if config.adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model,
                config.adapter,
                is_trainable=True,
            )
        
        self.model.to(device=self.device) # type: ignore # TODO fix for pylance should work rn but its not beautiful
    
    
    def forward(self, batch: dict[str, Any]) -> Any:
        return self.model(
            input_features=batch["input_features"],
            labels=batch["labels"]
        )
    
    @torch.inference_mode()
    def transcribe(self, audio_batch: list[np.ndarray], prompt: str | None = None, **kwargs):
        self.eval()
        
        features = self.processor.feature_extractor(audio_batch, sampling_rate=16000, return_tensors="pt").input_features # type: ignore # TODO FIX ME
        features = features.to(device=self.device, dtype=self.dtype)
        
        generation = {
            "language": self.config.language,
            "task": self.config.task,
            "num_beams": self.config.num_beams,
            "max_new_tokens": self.config.max_new_tokens,
            **kwargs,
        }
        
        active_prompt = (prompt if prompt is not None else self.config.prompt)
        
        if active_prompt:
            generation["prompt_ids"] = self.processor.get_prompt_ids(active_prompt, return_tensors="pt")
        
        token_ids = self.model.generate(input_features=features, **generation)
        
        transcripts = self.processor.batch_decode(token_ids, skip_special_tokens=True)
        
        if active_prompt:
            prefix = active_prompt.strip()
            transcripts = [
                text[len(prefix):].strip()
                if text.strip().startswith(prefix)
                else text.strip()
                for text in transcripts
            ]

        return [text.strip() for text in transcripts]