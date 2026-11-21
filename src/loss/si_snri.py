import torch
from torch import nn
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio


class SI_SNRiLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.si_snr = ScaleInvariantSignalNoiseRatio()

    def forward(self, reconstructed, targets, inputs, **batch,):
        reconstructed_score = self.si_snr(reconstructed, targets)
        if inputs.ndim == 2 and targets.ndim == 3:
            inputs = inputs.unsqueeze(1).expand(-1, targets.shape[1], -1)
        input_score = self.si_snr(inputs, targets)
        self.si_snr.reset()
        return {"loss": -(reconstructed_score - input_score)}


class PITSI_SNRiLoss(SI_SNRiLoss):
    def forward(self, reconstructed, targets, inputs, **batch):
        if reconstructed.ndim != 3 or reconstructed.shape[1] != 2:
            raise ValueError("PIT expects reconstructed waveforms of shape [B, 2, L]")
        if reconstructed.shape != targets.shape or inputs.shape != targets[:, 0].shape:
            raise ValueError("PIT expects matching targets [B, 2, L] and inputs [B, L]")

        source_loss = super().forward
        losses = []
        for predictions, references, mixture in zip(reconstructed, targets, inputs):
            pred1, pred2 = predictions
            s1, s2 = references
            l11 = source_loss(pred1, s1, mixture)["loss"]
            l12 = source_loss(pred1, s2, mixture)["loss"]
            l21 = source_loss(pred2, s1, mixture)["loss"]
            l22 = source_loss(pred2, s2, mixture)["loss"]
            direct = (l11 + l22) / 2
            swapped = (l21 + l12) / 2
            losses.append(torch.stack([direct, swapped]))

        best_losses, best_indices = torch.stack(losses).min(dim=1)
        permutations = torch.tensor([[0, 1], [1, 0]], device=reconstructed.device)
        return {
            "loss": best_losses.mean(),
            "pit_permutation": permutations[best_indices],
        }
