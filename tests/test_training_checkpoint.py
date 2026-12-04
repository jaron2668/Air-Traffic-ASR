import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from asr.models.base import ASRModel
from asr.training.trainer import ASRTrainer


class TinyModel(ASRModel):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0]))

    def forward(self, batch):
        return self.weight

    def transcribe(self, audio_batch, **kwargs):
        return ["transcript"] * len(audio_batch)

    def prepare_training_batch(self, batch):
        return batch

    def save_adapter(self, output_path=None):
        return None


def _trainer(model, output_dir):
    config = SimpleNamespace(
        learning_rate=0.01,
        weight_decay=0.0,
        gradient_accumulation_steps=1,
        epochs=3,
        warmup_steps=0,
        max_grad_norm=1.0,
    )
    return ASRTrainer(
        model=model,
        train_loader=[None],
        validation_loader=[None],
        config=config,
        output_dir=Path(output_dir),
        adapter_output_path=Path(output_dir) / "adapter",
    )


def test_checkpoint_restores_optimizer_history_and_rng_state():
    with tempfile.TemporaryDirectory() as directory:
        first = _trainer(TinyModel(), Path(directory) / "first")
        first.optimizer.zero_grad()
        first.model.weight.grad = torch.ones_like(first.model.weight)
        first.optimizer.step()
        first.scheduler.step()
        first.best_validation_loss = 0.25
        first.history = [
            {
                "epoch": 1,
                "train_loss": 0.5,
                "validation_loss": 0.25,
                "learning_rate": 0.01,
            }
        ]

        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)
        checkpoint_path = first.save_checkpoint(epoch=1)
        expected_random = (
            random.random(),
            float(np.random.random()),
            torch.rand(3),
        )

        second = _trainer(TinyModel(), Path(directory) / "second")
        random.seed(29)
        np.random.seed(29)
        torch.manual_seed(29)

        completed_epoch = second.load_checkpoint(checkpoint_path)
        actual_random = (
            random.random(),
            float(np.random.random()),
            torch.rand(3),
        )

    assert completed_epoch == 1
    assert torch.equal(first.model.weight, second.model.weight)
    assert second.best_validation_loss == 0.25
    assert second.history == first.history
    assert second.scheduler.state_dict() == first.scheduler.state_dict()
    assert torch.equal(expected_random[2], actual_random[2])
    assert expected_random[:2] == actual_random[:2]
