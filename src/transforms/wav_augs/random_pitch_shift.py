import torch
import torchaudio
from torch import Tensor, nn, arange
import random
import pathlib
import torchaudio.functional as F
from src.transforms.wav_augs.base import BaseWaveAug


class RandomPitchShift(BaseWaveAug):
    def __init__(
        self,
        sample_rate: int,
        min_steps: float = -2.0,
        max_steps: float = 2.0,
        prob: float = 0.5,
    ):
        super().__init__(p=prob)
        self.sample_rate = sample_rate
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.prob = prob

    @torch.no_grad()
    def augment(self, wav: Tensor) -> Tensor:
        n_steps = int(
            random.uniform(
                self.min_steps,
                self.max_steps,
            )
        )

        waveform = wav.unsqueeze(0)

        transform = torchaudio.transforms.PitchShift(
            sample_rate=self.sample_rate,
            n_steps=n_steps,
        ).to(device=waveform.device)

        result = transform(waveform)
        # чтобы аугментация не участвовала в графе градиентов.
        return result.squeeze(0).detach()
