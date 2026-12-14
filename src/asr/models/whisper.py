from asr.models.base import ASRModel
from asr.config.schema import AdapterConfig
import torch
from torch import nn
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from typing import Any
import numpy as np
from dataclasses import dataclass
from pathlib import Path

@dataclass
class WhisperConfig:
    model_name: str = "openai/whisper-large-v3-turbo"
    adapter: AdapterConfig | None = None
    prompt: str | None = None
    
    language: str = "en"
    task: str = "transcribe"
    
    num_beams: int = 1
    max_new_tokens: int = 128
    no_repeat_ngram_size: int | None = None
    repetition_penalty: float | None = None
    suppress_tokens: list[int] | None = None
    suppress_blank: bool | None = None
    temperature: float | None = None
    length_penalty: float | None = None
    early_stopping: bool | None = None
    
    device: str = "auto"
    dtype: str = "auto"


class WhisperModel(ASRModel):
    
    def __init__(self, config: WhisperConfig, training: bool = False):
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
        
        self.model = WhisperForConditionalGeneration.from_pretrained(config.model_name, dtype=self.dtype)
        
        self.model.generation_config.language = config.language
        self.model.generation_config.task = config.task

        self.processor.tokenizer.set_prefix_tokens(
            language=config.language,
            task=config.task,
        )

        
        # load LoRA
        if config.adapter is not None:
            self._load_or_create_adapter(training)
        
        self.model.to(device=self.device) # type: ignore # TODO fix for pylance should work rn but its not beautiful
    
    
    def forward(self, batch: dict[str, Any]) -> Any:
        return self.model(
            input_features=batch["input_features"],
            labels=batch["labels"]
        )
    
    @torch.inference_mode()
    def transcribe(self, audio_batch: list[np.ndarray], prompt: str | None = None, **kwargs):
        self.eval()
        
        features = self.processor.feature_extractor(audio_batch, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
        input_features = features.input_features.to(device=self.device, dtype=self.dtype)
        attention_mask = features.attention_mask.to(device=self.device)
        
        generation = {
            "language": self.config.language,
            "task": self.config.task,
            "num_beams": self.config.num_beams,
            "max_new_tokens": self.config.max_new_tokens,
            **kwargs,
        }

        # only set if not none to keep default values
        for key in (
            "no_repeat_ngram_size",
            "repetition_penalty",
            "suppress_tokens",
            "suppress_blank",
            "temperature",
            "length_penalty",
            "early_stopping",
        ):
            value = getattr(self.config, key)
            if value is not None:
                generation[key] = value
        
        active_prompt = (prompt if prompt is not None else self.config.prompt)
        
        if active_prompt:
            prompt_ids = self.processor.get_prompt_ids(active_prompt, return_tensors="pt")
            generation["prompt_ids"] = prompt_ids.to(device=self.device)
        
        token_ids = self.model.generate(input_features=input_features, attention_mask=attention_mask, **generation)
        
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
    
    
    def prepare_training_batch(
        self,
        batch: dict[str, Any],
    ) -> dict[str, torch.Tensor]:

        audio_batch = batch["audio"]
        texts = [sample.text for sample in batch["samples"]]

        # extract audio features
        features = self.processor.feature_extractor(
            audio_batch,
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features

        features = features.to(
            device=self.device,
            dtype=self.dtype,
        )

        tokenized = self.processor.tokenizer(
            texts,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        
        labels = tokenized.input_ids
        
        # mask the padding positions
        labels = labels.masked_fill(
            tokenized.attention_mask.ne(1),
            -100,
        )
        return {
            "input_features": features,
            "labels": labels.to(self.device),
        }
    
    
    def _load_or_create_adapter(self, training: bool) -> None:

        from peft import LoraConfig, PeftModel, get_peft_model

        adapter = self.config.adapter

        if adapter is None:
            return

        if adapter.method != "lora":
            raise ValueError(f"Unsupported adapter method: {adapter.method}")

        adapter_path = Path(adapter.path) if adapter.path is not None else None

        # existing adapter -> load it
        if adapter_path is not None and adapter_path.exists():

            if not (adapter_path / "adapter_config.json").exists():
                raise ValueError(f"Invalid LoRA adapter directory: {adapter_path}")

            self.model = PeftModel.from_pretrained(
                self.model,
                str(adapter_path),
                is_trainable=training,
            )

            print(f"Loaded LoRA adapter from {adapter_path}")

        else:

            # evaluation must never silently create an untrained adapter
            if not training:
                if adapter_path is None:
                    raise ValueError("An adapter path must be configured for evaluation")
                raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")

            # create new LoRA adapter
            lora_config = LoraConfig(
                r=adapter.r,
                lora_alpha=adapter.alpha,
                lora_dropout=adapter.dropout,
                target_modules=adapter.target_modules,
                bias="none",
                task_type=None,
            )

            self.model = get_peft_model(
                self.model,
                lora_config,
            )

            print(
                "Created new LoRA adapter"
                if adapter_path is None
                else f"Created new LoRA adapter for {adapter_path}"
            )

        self.model.print_trainable_parameters()


    def save_adapter(self, output_path: Path | None = None) -> None:

        if self.config.adapter is None:
            raise RuntimeError("Cannot save adapter: no adapter configured")

        if not hasattr(self.model, "save_pretrained"):
            raise RuntimeError("Current model does not support adapter saving")

        config_path = self.config.adapter.path

        if output_path is None and config_path is None:
            raise RuntimeError("Adapter path is not configured.")

        adapter_path = output_path if output_path is not None else Path(config_path) # type: ignore - can't be None


        adapter_path.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(str(adapter_path))

        print(f"Saved LoRA adapter to {adapter_path}")
