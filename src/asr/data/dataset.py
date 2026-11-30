from abc import ABC, abstractmethod
from torch.utils.data import Dataset, ConcatDataset
from datasets import load_dataset, Audio
from asr.data.sample import ASRSample
from typing import cast

class ASRDataset(Dataset, ABC):
    
    @abstractmethod
    def __len__(self) -> int:
        pass
    
    @abstractmethod
    def __getitem__(self, index: int) -> dict:
        pass
    
    @property
    @abstractmethod
    def dataset_name(self) -> str:
        pass

class UWBATCCDataset(ASRDataset):
    
    def __init__(self, split: str = "train", sampling_rate: int = 16000):
        self.split = split
        self.sampling_rate = sampling_rate
        
        self.data = load_dataset("Jzuluaga/uwb_atcc", split=split)
        self.data = self.data.cast_column("audio", Audio(sampling_rate=sampling_rate))

    @property
    def dataset_name(self) -> str:
        return "uwb_atcc"
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, index: int) -> ASRSample:
        item = self.data[index]
        
        audio = item["audio"]
        
        return ASRSample(
            id=item["id"],
            audio=audio["array"],
            sampling_rate=audio["sampling_rate"],
            text=item["text"],
            dataset=self.dataset_name,
            duration=item["duration"],
            metadata={
                "segment_start_time": item["segment_start_time"],
                "segment_end_time": item["segment_end_time"],
            }
        )


class ASRDatasetCollection(ConcatDataset):
    
    def __init__(self, datasets: list[ASRDataset]):
        if not datasets:
            raise ValueError("At least one dataset is required")
        
        super().__init__(datasets)
    
    @property
    def dataset_names(self) -> list[str]:
        datasets = cast(list[ASRDataset], self.datasets)
        return [dataset.dataset_name for dataset in datasets]