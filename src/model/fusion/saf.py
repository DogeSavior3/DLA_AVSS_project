from torch import nn
from torch.nn import functional as F


class SAFBlock(nn.Module):
    def __init__(self, audio_channels=64, video_channels=512):
        super().__init__()
        self.conv = nn.Conv1d(
            video_channels, 2 * audio_channels, kernel_size=1
        )

    def forward(self, audio, video):
        # audio: [B, Ca, Ta, F]
        # video: [B, Cv, Tv]
        params = self.conv(video)
        params = F.interpolate(params, size=audio.shape[2], mode="nearest")
        gamma, beta = params.chunk(2, dim=1)
        return audio * (1 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
