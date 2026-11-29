
from asr.data.dataset import UWBATCCDataset
from asr.data.loader import create_dataloader

from asr.models.config import WhisperConfig
from asr.models.whisper import WhisperModel

from asr.evaluation.evaluator import ASREvaluator

from pathlib import Path


def main():

    # 1. Dataset laden
    dataset = UWBATCCDataset(
        split="test",
        sampling_rate=16000,
    )

    # 2. DataLoader erstellen
    dataloader = create_dataloader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # 3. Modell konfigurieren
    config = WhisperConfig(
        model_name="openai/whisper-large-v3-turbo",
        device="auto",
        dtype="auto",
        language="en",
        num_beams=1,
        max_new_tokens=128,
    )

    # 4. Modell laden
    model = WhisperModel(config)

    # 5. Evaluator erstellen
    evaluator = ASREvaluator(model)

    # 6. Evaluation durchführen
    metrics = evaluator.evaluate(
        dataloader,
        output_dir=Path("../results/whisper_baseline"),
    )

    print("\nEvaluation results:")
    for name, value in metrics.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
