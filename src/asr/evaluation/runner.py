from dataclasses import asdict
from pathlib import Path
from datetime import datetime
import json
import platform
import random
import numpy as np
import torch
import transformers
import yaml
import subprocess

from asr.config.schema import ASRConfig
from asr.data.factory import create_datasets
from asr.data.loader import create_dataloader
from asr.models.factory import create_model
from asr.evaluation.evaluator import ASREvaluator


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _get_git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

def save_environment(output_dir: Path) -> None:
    environment = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "git_commit": _get_git_commit(),
    }

    with (output_dir / "environment.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(environment, file, indent=2)


def run_evaluation(config: ASRConfig) -> dict:

    # seed run
    set_seed(config.experiment.seed)

    # create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = (
        Path(config.experiment.output_dir)
        / config.experiment.name
        / f"run_{timestamp}"
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    # == reproduction stuff ==

    # save resolved config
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

    # == prep dataset/loader ==

    if not config.data.test:
        raise ValueError(
            "No test datasets configured. "
            "Please define data.test in your YAML config."
        )

    datasets = create_datasets(config.data, seed=config.experiment.seed)

    test_dataset = datasets["test"]

    if test_dataset is None:
        raise ValueError("No test dataset configured.")

    dataloader = create_dataloader(
        test_dataset,
        batch_size=config.runtime.batch_size,
        shuffle=False,
        num_workers=config.runtime.num_workers,
        pin_memory=config.runtime.pin_memory,
    )
    # ====

    # load model
    model = create_model(config.model)

    # run evaluation
    evaluator = ASREvaluator(model)

    metrics = evaluator.evaluate(
        dataloader,
        output_dir=output_dir,
    )

    return metrics
