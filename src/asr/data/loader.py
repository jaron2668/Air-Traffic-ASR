from torch.utils.data import DataLoader
from asr.data.dataset import ASRDatasetCollection
from asr.data.collator import ASRCollator


def create_dataloader(
    dataset: ASRDatasetCollection,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=ASRCollator(),
    )
