import math
from collections import defaultdict
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset
from asr.config.schema import DataConfig, DatasetConfig
from asr.data.dataset import UWBATCCDataset


DATASET_REGISTRY = {
    "uwb_atcc": UWBATCCDataset,
}

SPLIT_NAMES = ("train", "validation", "test")


def _load_dataset(config: DatasetConfig, sampling_rate: int) -> Dataset:

    if config.name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset: {config.name}. "
            f"Available datasets: {list(DATASET_REGISTRY)}"
        )
    dataset_cls = DATASET_REGISTRY[config.name]
    return dataset_cls(split=config.split, sampling_rate=sampling_rate)


def _calculate_sizes(total_size: int, fractions: dict[str, float]) -> dict[str, int]:
    exact_sizes = {
        name: total_size * fraction
        for name, fraction in fractions.items()
    }
    sizes = {
        name: math.floor(size)
        for name, size in exact_sizes.items()
    }

    remaining = total_size - sum(sizes.values())
    order = sorted(
        fractions,
        key=lambda name: exact_sizes[name] - sizes[name],
        reverse=True,
    )

    for name in order[:remaining]:
        sizes[name] += 1

    for name, size in sizes.items():
        if size == 0:
            raise ValueError(f"Dataset is too small: split '{name}' would contain zero samples.")
    
    return sizes


def create_datasets(config: DataConfig, seed: int = 42) -> dict[str, Dataset | None]:
    # group configurations by original dataset and split
    groups = defaultdict(dict)

    for target_split in SPLIT_NAMES:
        entries = getattr(config, target_split)

        for entry in entries:
            key = (entry.name, entry.split)

            if target_split in groups[key]:
                raise ValueError(f"Duplicate configuration for {key} in {target_split}.")

            if not 0 < entry.fraction <= 1:
                raise ValueError(f"Invalid fraction {entry.fraction} for {key}.")

            groups[key][target_split] = entry.fraction

    if not groups:
        raise ValueError("No datasets configured.")

    # every source dataset must be completely allocated
    for key, fractions in groups.items():
        total_fraction = sum(fractions.values())

        if not math.isclose(total_fraction, 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError(f"Fractions for dataset {key} must sum to 1.0. Got {total_fraction}.")

    result = {split: [] for split in SPLIT_NAMES}

    # use one deterministic generator for the entire run
    generator = torch.Generator().manual_seed(seed)

    for (name, source_split), fractions in groups.items():

        source_config = DatasetConfig(
            name=name,
            split=source_split,
        )

        # load the original dataset only once
        dataset = _load_dataset(source_config, config.sampling_rate)

        total_size = len(dataset)

        if total_size == 0:
            raise ValueError(f"Dataset {name}/{source_split} is empty.")

        sizes = _calculate_sizes(total_size, fractions)

        # one shared permutation guarantees disjoint subsets
        indices = torch.randperm(
            total_size,
            generator=generator,
        ).tolist()

        offset = 0

        for target_split in SPLIT_NAMES:
            if target_split not in fractions:
                continue

            size = sizes[target_split]

            split_indices = indices[offset:offset + size]
            offset += size

            result[target_split].append(
                Subset(dataset, split_indices)
            )

    # combine multiple source datasets for each target split
    return {
        split: (
            ConcatDataset(datasets)
            if datasets else None
        )
        for split, datasets in result.items()
    }
