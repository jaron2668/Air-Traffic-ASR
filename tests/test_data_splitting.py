import torch
import pytest
from torch.utils.data import Dataset
from asr.config.schema import DataConfig, DatasetConfig
from asr.data import factory

def get_indices(dataset):
    return dataset.datasets[0].indices

class DummyDataset(Dataset):

    def __init__(self, split: str):
        self.split = split
        self.samples = list(range(100))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def fake_load_dataset(config, sampling_rate):
    return DummyDataset(config.split)


def test_train_validation_are_disjoint(monkeypatch):

    monkeypatch.setattr(
        factory,
        "_load_dataset",
        fake_load_dataset,
    )

    config = DataConfig(
        train=[
            DatasetConfig("uwb_atcc", "train", 0.9)
        ],
        validation=[
            DatasetConfig("uwb_atcc", "train", 0.1)
        ],
        test=[
            DatasetConfig("uwb_atcc", "test", 1.0)
        ],
    )

    datasets = factory.create_datasets(config, seed=42)

    train_indices = set(get_indices(datasets["train"]))
    validation_indices = set(get_indices(datasets["validation"]))

    assert len(train_indices) == 90
    assert len(validation_indices) == 10

    assert train_indices.isdisjoint(validation_indices)


def test_split_is_reproducible(monkeypatch):

    monkeypatch.setattr(
        factory,
        "_load_dataset",
        fake_load_dataset,
    )

    config = DataConfig(
        train=[
            DatasetConfig("uwb_atcc", "train", 0.9)
        ],
        validation=[
            DatasetConfig("uwb_atcc", "train", 0.1)
        ],
    )

    first = factory.create_datasets(config, seed=42)
    second = factory.create_datasets(config, seed=42)

    assert get_indices(first["train"]) == get_indices(second["train"])
    assert get_indices(first["validation"]) == get_indices(second["validation"])


def test_invalid_fractions_raise_error(monkeypatch):

    monkeypatch.setattr(
        factory,
        "_load_dataset",
        fake_load_dataset,
    )

    config = DataConfig(
        train=[
            DatasetConfig("uwb_atcc", "train", 0.8)
        ],
        validation=[
            DatasetConfig("uwb_atcc", "train", 0.1)
        ],
    )

    with pytest.raises(ValueError, match="sum to 1.0"):
        factory.create_datasets(config)


def test_different_sources_are_loaded_separately(monkeypatch):

    monkeypatch.setattr(
        factory,
        "_load_dataset",
        fake_load_dataset,
    )

    config = DataConfig(
        train=[
            DatasetConfig("uwb_atcc", "train", 1.0)
        ],
        test=[
            DatasetConfig("uwb_atcc", "test", 1.0)
        ],
    )

    datasets = factory.create_datasets(config, seed=42)

    assert len(datasets["train"]) == 100
    assert len(datasets["test"]) == 100
