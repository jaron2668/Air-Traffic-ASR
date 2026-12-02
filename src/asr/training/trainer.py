import json
from pathlib import Path
from typing import Any
import math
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
    ):
        self.model = model
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.config = config
        self.output_dir = output_dir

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

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _create_scheduler(self):

        warmup_steps = self.config.warmup_steps
        total_steps = max(1, self.total_steps)

        def lr_lambda(current_step: int):

            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)

            progress = (
                current_step - warmup_steps
            ) / max(1, total_steps - warmup_steps)

            return max(0.0, 1.0 - progress)

        return LambdaLR(
            self.optimizer,
            lr_lambda,
        )

    def train(self, start_epoch: int = 0) -> dict[str, Any]:

        history = []

        for epoch in range(start_epoch, self.config.epochs):

            train_loss = self.train_epoch()

            validation_loss = self.validate()

            epoch_metrics = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
            }

            history.append(epoch_metrics)

            print(
                f"Epoch {epoch + 1}: "
                f"train_loss={train_loss:.4f}, "
                f"validation_loss={validation_loss:.4f}"
            )

            if validation_loss < self.best_validation_loss:

                self.best_validation_loss = validation_loss

                self.model.save_adapter()

                print("Saved new best adapter.")

            self.save_checkpoint(epoch + 1)

        with (self.output_dir / "training_history.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(history, file, indent=2)

        return {
            "best_validation_loss": self.best_validation_loss,
            "epochs_completed": self.config.epochs,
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

    
    def save_checkpoint(self, epoch: int) -> None:

        trainable_parameters = {
            name: parameter.detach().cpu()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }

        checkpoint = {
            "epoch": epoch,
            "trainable_parameters": trainable_parameters,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_validation_loss": self.best_validation_loss,
        }

        torch.save(
            checkpoint,
            self.output_dir / "last_checkpoint.pt",
        )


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

        completed_epoch = checkpoint["epoch"]

        print(f"Resuming training after epoch {completed_epoch}")

        return completed_epoch

