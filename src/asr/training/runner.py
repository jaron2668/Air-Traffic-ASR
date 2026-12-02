from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import yaml
from asr.config.schema import ASRConfig
from asr.data.factory import create_datasets
from asr.data.loader import create_dataloader
from asr.models.factory import create_model
from asr.training.trainer import ASRTrainer
from asr.evaluation.runner import set_seed, save_environment


def run_training(config: ASRConfig) -> dict:

    if config.model.adapter is None:
        raise ValueError("Training currently requires an adapter configuration")

    if config.model.adapter.path is None:
        raise ValueError("An adapter path must be configured for training")

    # seed for reproducibility
    set_seed(config.experiment.seed)

    # create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = (
        Path(config.experiment.output_dir)
        / config.experiment.name
        / f"run_{timestamp}"
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    # save resolved configuration
    with (output_dir / "config.yaml").open(
        "w", encoding="utf-8"
    ) as file:
        yaml.safe_dump(
            asdict(config),
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    # save environment information
    save_environment(output_dir)

    # create datasets
    datasets = create_datasets(
        config.data,
        seed=config.experiment.seed,
    )

    train_dataset = datasets["train"]
    validation_dataset = datasets["validation"]

    if train_dataset is None:
        raise ValueError("Training dataset is required.")

    if validation_dataset is None:
        raise ValueError("Validation dataset is required.")

    # create DataLoaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=config.runtime.batch_size,
        shuffle=True,
        num_workers=config.runtime.num_workers,
        pin_memory=config.runtime.pin_memory,
    )

    validation_loader = create_dataloader(
        validation_dataset,
        batch_size=config.runtime.batch_size,
        shuffle=False,
        num_workers=config.runtime.num_workers,
        pin_memory=config.runtime.pin_memory,
    )

    # load model with training enabled
    model = create_model(
        config.model,
        training=True,
    )

    # initialize trainer
    trainer = ASRTrainer(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        config=config.training,
        output_dir=output_dir,
    )

    # start training
    metrics = trainer.train()

    return metrics
