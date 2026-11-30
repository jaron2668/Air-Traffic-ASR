from dataclasses import dataclass

from asr.data.sample import ASRSample


@dataclass
class ASRCollator:

    def __call__(
        self,
        samples: list[ASRSample],
    ) -> dict:

        if not samples:
            raise ValueError("Cannot collate an empty batch.")

        return {
            "audio": [sample.audio for sample in samples],
            "samples": samples,
        }
