from torch import nn
from torch.nn import functional as F


class MSSTFTLoss(nn.Module):
    """Multi-resolution STFT loss on matching waveforms of shape [B, S, T]."""

    def __init__(
        self,
        fft_sizes=(256, 512, 1024),
        hop_sizes=(64, 128, 256),
        win_lengths=(256, 512, 1024),
    ):
        super().__init__()
        from auraloss.freq import MultiResolutionSTFTLoss

        self.loss = MultiResolutionSTFTLoss(
            fft_sizes=fft_sizes, hop_sizes=hop_sizes, win_lengths=win_lengths
        )
        self.min_length = max(fft_sizes) // 2 + 1

    def forward(self, reconstructed, targets, **batch):
        reconstructed = reconstructed.float()
        targets = targets.float()
        padding = self.min_length - reconstructed.shape[-1]
        if padding > 0:
            # inforce zero padding if needed.
            reconstructed = F.pad(reconstructed, (0, padding))
            targets = F.pad(targets, (0, padding))
        return {"loss": self.loss(reconstructed, targets)}
