import numpy as np
import torch

from asr.data.sample import ASRSample
from asr.models.whisper import WhisperConfig, WhisperModel


def test_whisper_training_preprocessing():

    config = WhisperConfig(
        model_name="openai/whisper-large-v3-turbo",
        language="en",
        task="transcribe",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    model = WhisperModel(config)

    samples = [
        ASRSample(
            id="test_1",
            audio=np.zeros(16000, dtype=np.float32),
            sampling_rate=16000,
            text="hello tower",
            dataset="test",
            duration=1.0,
            metadata={},
        ),
        ASRSample(
            id="test_2",
            audio=np.zeros(24000, dtype=np.float32),
            sampling_rate=16000,
            text="cleared for takeoff",
            dataset="test",
            duration=1.5,
            metadata={},
        ),
    ]

    batch = {
        "audio": [sample.audio for sample in samples],
        "samples": samples,
    }

    processed = model.prepare_training_batch(batch)

    assert processed["input_features"].shape[0] == 2
    assert processed["labels"].shape[0] == 2

    assert processed["input_features"].dtype in (
        torch.float16,
        torch.float32,
        torch.bfloat16,
    )

    assert processed["labels"].dtype == torch.long

    assert processed["labels"].device == model.device
