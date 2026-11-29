from dataclasses import dataclass

@dataclass
class WhisperConfig:
    model_name: str = "openai/whisper-large-v3-turbo"
    adapter: str | None = None
    
    language: str = "en"
    task: str = "transcribe"
    
    num_beams: int = 1
    max_new_tokens: int = 128
    
    prompt: str | None = None
    
    device: str = "auto"
    dtype: str = "auto"