from asr.data.dataset import ASRDatasetCollection, UWBATCCDataset
from asr.config.schema import DataConfig


DATASET_REGISTRY = {
    "uwb_atcc": UWBATCCDataset,
}


def create_dataset(config: DataConfig) -> ASRDatasetCollection:
    datasets = []

    for dataset_config in config.datasets:
        dataset_cls = DATASET_REGISTRY[dataset_config.name]

        dataset = dataset_cls(split=dataset_config.split, sampling_rate=config.sampling_rate)
        datasets.append(dataset)

    return ASRDatasetCollection(datasets)
