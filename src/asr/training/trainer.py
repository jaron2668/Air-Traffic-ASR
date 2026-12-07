import json
import random
from pathlib import Path
from typing import Any, Callable
import math
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from asr.models.base import ASRModel


class ASRTrainer:

    def __init__(
        self,
        model: ASRModel,
        train_loader,
        validation_loader,
        config,
        output_dir: Path,
        adapter_output_path: Path,
        latest_adapter_output_path: Path | None = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.config = config
        self.output_dir = output_dir
        self.adapter_output_path = adapter_output_path
        self.latest_adapter_output_path = latest_adapter_output_path

        self.device = next(model.parameters()).device

        self.optimizer = AdamW(
            [
                p for p in model.parameters()
                if p.requires_grad
            ],
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.total_steps = (
            math.ceil(
                len(train_loader)
                / config.gradient_accumulation_steps
            )
            * config.epochs
        )

        self.scheduler = self._create_scheduler()

        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp,
        )

        self.best_validation_loss = float("inf")
        self.history: list[dict[str, int | float]] = []

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _create_scheduler(self):
        warmup_steps = self.config.warmup_steps
        total_steps = max(1, self.total_steps)

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)

            progress = (current_step - warmup_steps) / max(
                1, total_steps - warmup_steps
            )
            return max(0.0, 1.0 - progress)

        return LambdaLR(
            self.optimizer,
            lr_lambda,
        )

    def _rebase_scheduler_learning_rate(self) -> None:
        multiplier = self.scheduler.lr_lambdas[0](self.scheduler.last_epoch)
        learning_rates = [
            base_lr * multiplier for base_lr in self.scheduler.base_lrs
        ]

        for group, lr in zip(self.optimizer.param_groups, learning_rates):
            group["lr"] = lr

        self.scheduler._last_lr = learning_rates

    def train(
        self,
        start_epoch: int = 0,
        on_epoch_end: Callable[
            [int, dict[str, int | float], bool],
            None,
        ] | None = None,
    ) -> dict[str, Any]:

        for epoch in range(start_epoch, self.config.epochs):

            learning_rate = self.optimizer.param_groups[0]["lr"]
            train_loss = self.train_epoch()

            validation_loss = self.validate()

            epoch_metrics = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": learning_rate,
            }

            self.history.append(epoch_metrics)

            print(
                f"Epoch {epoch + 1}: "
                f"train_loss={train_loss:.4f}, "
                f"validation_loss={validation_loss:.4f}"
            )

            is_best = validation_loss < self.best_validation_loss
            if is_best:

                self.best_validation_loss = validation_loss

                self.model.save_adapter(self.adapter_output_path)

                print("Saved new best adapter.")

            if self.latest_adapter_output_path is not None:
                self.model.save_adapter(self.latest_adapter_output_path)

            with (self.output_dir / "training_history.json").open("w", encoding="utf-8") as file:
                json.dump(self.history, file, indent=2)

            self.save_checkpoint(epoch + 1)

            if on_epoch_end is not None:
                on_epoch_end(epoch + 1, epoch_metrics, is_best)

        return {
            "best_validation_loss": self.best_validation_loss,
            "epochs_completed": (
                self.history[-1]["epoch"] if self.history else start_epoch
            ),
        }

    
    def train_epoch(self) -> float:

        self.model.train()

        total_loss = 0.0
        total_samples = 0

        accumulation_steps = self.config.gradient_accumulation_steps
        num_batches = len(self.train_loader)

        self.optimizer.zero_grad(set_to_none=True)

        progress = tqdm(self.train_loader, desc="Training")

        for step, batch in enumerate(progress):

            batch_size = len(batch["samples"])

            # determine actual accumulation group size
            group_start = (step // accumulation_steps) * accumulation_steps
            group_end = min(
                group_start + accumulation_steps,
                num_batches,
            )
            group_size = group_end - group_start

            prepared_batch = self.model.prepare_training_batch(batch)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                outputs = self.model(prepared_batch)
                loss = outputs.loss
                scaled_loss = loss / group_size

            self.scaler.scale(scaled_loss).backward()

            should_update = (
                (step + 1) % accumulation_steps == 0
                or (step + 1) == num_batches
            )

            if should_update:

                self.scaler.unscale_(self.optimizer)

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )

                self.scaler.step(self.optimizer)
                self.scaler.update()

                self.scheduler.step()

                self.optimizer.zero_grad(set_to_none=True)

            total_loss += loss.detach().item() * batch_size
            total_samples += batch_size

            progress.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(1, total_samples)


    @torch.no_grad()
    def validate(self) -> float:

        self.model.eval()

        total_loss = 0.0
        total_samples = 0

        for batch in tqdm(
            self.validation_loader,
            desc="Validation",
        ):

            batch_size = len(batch["samples"])

            prepared_batch = self.model.prepare_training_batch(
                batch
            )

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):

                outputs = self.model(prepared_batch)

            total_loss += outputs.loss.item() * batch_size
            total_samples += batch_size

        return total_loss / max(1, total_samples)

    
    def save_checkpoint(self, epoch: int) -> Path:

        trainable_parameters = {
            name: parameter.detach().cpu()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }

        checkpoint = {
            "epoch": epoch,
            "total_steps": self.total_steps,
            "trainable_parameters": trainable_parameters,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_validation_loss": self.best_validation_loss,
            "history": self.history,
            "rng_state": {
                "python": random.getstate(),
                "numpy": self._numpy_rng_state(),
                "torch": torch.get_rng_state(),
                "cuda": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else []
                ),
            },
        }

        checkpoint_path = self.output_dir / "last_checkpoint.pt"
        torch.save(
            checkpoint,
            checkpoint_path,
        )
        return checkpoint_path

    @staticmethod
    def _numpy_rng_state() -> dict[str, Any]:
        state = np.random.get_state()
        return {
            "bit_generator": state[0],
            "keys": state[1].tolist(),
            "position": state[2],
            "has_gaussian": state[3],
            "cached_gaussian": state[4],
        }


    def load_checkpoint(self, checkpoint_path: Path) -> int:

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        parameters = dict(self.model.named_parameters())

        with torch.no_grad():
            for name, saved_parameter in checkpoint[
                "trainable_parameters"
            ].items():

                if name not in parameters:
                    raise ValueError(f"Checkpoint parameter not found: {name}")

                parameters[name].copy_(
                    saved_parameter.to(
                        device=parameters[name].device,
                        dtype=parameters[name].dtype,
                    )
                )

        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.scaler.load_state_dict(checkpoint["scaler"])

        self.best_validation_loss = checkpoint[
            "best_validation_loss"
        ]
        self.history = checkpoint["history"]

        completed_epoch = checkpoint["epoch"]
        previous_total_steps = checkpoint.get("total_steps")
        schedule_extended = (
            previous_total_steps < self.total_steps
            if previous_total_steps is not None
            else completed_epoch < self.config.epochs
            and any(group["lr"] <= 0 for group in self.optimizer.param_groups)
        )

        if schedule_extended:
            self._rebase_scheduler_learning_rate()

        rng_state = checkpoint["rng_state"]
        random.setstate(rng_state["python"])
        numpy_state = rng_state["numpy"]
        np.random.set_state(
            (
                numpy_state["bit_generator"],
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                numpy_state["position"],
                numpy_state["has_gaussian"],
                numpy_state["cached_gaussian"],
            )
        )
        torch.set_rng_state(rng_state["torch"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng_state["cuda"])

        print(f"Resuming training after epoch {completed_epoch}")

        return completed_epoch
