import torch
from torch import Tensor, nn
from abc import abstractmethod, ABCMeta


class BaseWaveAug(nn.Module, metaclass=ABCMeta):
    def __init__(self, p=0.5):
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError("prob must be in [0, 1]")
        self.p = p

    def forward(self, wav):
        if torch.rand(()).item() < self.p:
            return self.augment(wav)
        return wav

    @abstractmethod
    def augment(self, wav: Tensor) -> Tensor:
        raise NotImplementedError()
