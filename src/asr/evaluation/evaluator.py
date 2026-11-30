from asr.models.base import ASRModel
from asr.evaluation.normalisation import normalize_prediction_for_metrics, normalize_reference_for_metrics
import torch
from pathlib import Path
from typing import Any
import time
from tqdm import tqdm
import jiwer
import json

class ASREvaluator:
    
    def __init__(self, model: ASRModel):
        self.model = model
    
    @torch.inference_mode()
    def evaluate(self, dataloader, output_dir: Path) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        was_training = self.model.training
        self.model.eval()
        
        records = []
        started = time.monotonic()
        
        try:
            for batch in tqdm(dataloader, desc="Evaluating"):
                predictions = self.model.transcribe(batch["audio"])
                
                for sample, prediction in zip(batch["samples"], predictions):
                    records.append({
                        "id": sample.id,
                        "reference": sample.text,
                        "prediction": prediction,
                        "dataset": sample.dataset,
                        "metadata": sample.metadata,
                    })
        finally:
            self.model.train(was_training)
        
        elapsed = time.monotonic() - started
        
        for record in records:
            record["reference_normalized"] = normalize_reference_for_metrics(
                record["reference"]
            )
            record["prediction_normalized"] = normalize_prediction_for_metrics(
                record["prediction"]
            )

        references = [record["reference"] for record in records]
        hypotheses = [record["prediction"] for record in records]
        normalized_references = [
            record["reference_normalized"] for record in records
        ]
        normalized_hypotheses = [
            record["prediction_normalized"] for record in records
        ]
        
        metrics = {
            "n_samples": len(records),
            "WER": jiwer.wer(references, hypotheses),
            "CER": jiwer.cer(references, hypotheses),
            "WER_normalized": jiwer.wer(
                normalized_references, normalized_hypotheses
            ),
            "CER_normalized": jiwer.cer(
                normalized_references, normalized_hypotheses
            ),
            "total_time_seconds": round(elapsed, 3),
            "seconds_per_sample": (
                round(elapsed / len(records), 3)
                if records else None
            ),
        }
        
        with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2, ensure_ascii=False)
        
        with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as file:
            file.write(
                "\n".join(
                    json.dumps(record, ensure_ascii=False)
                    for record in records
                ) + "\n"
            )
        
        return metrics