import torch
from torch import nn
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio


class SI_SNRiLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.si_snr = ScaleInvariantSignalNoiseRatio()

    def forward(self, reconstructed, targets, inputs, **batch,):
        reconstructed_score = self.si_snr(reconstructed, targets)
        input_score = self.si_snr(inputs, targets)
        self.si_snr.reset()
        return {"loss": -(reconstructed_score - input_score)}
