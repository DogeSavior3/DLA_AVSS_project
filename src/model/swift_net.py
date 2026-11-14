from torch import nn

from src.model.swift_net_blocks import FTGSBlock


class SwiftNet(nn.Module):
    def __init__(self, N, in_channels, out_channels, freq_kernel_size, freq_hidden_size, time_hidden_size):
        super().__init__()

        self.ftgs = nn.Sequential()
        self.first_ftgs = FTGSBlock(
            in_channels, out_channels, freq_kernel_size, freq_hidden_size, time_hidden_size,
        )
        for _ in range(N-1):
            self.ftgs.append(
                FTGSBlock(out_channels, out_channels, freq_kernel_size, freq_hidden_size, time_hidden_size,)
            )
        self.relu = nn.ReLU()
        self.mask_head = nn.Conv2d(out_channels, 2 * in_channels, 1)

    def forward(self, spectrogram, s1=None, s2=None, video_s1=None, video_s2=None, **batch):
        # spec: [B, F, T]
        x = spectrogram.transpose(1, 2).unsqueeze(1)
        # x: [B, 1, T, F]
        x = self.first_ftgs(x)
        # place for SAF and lightvid 
        x = self.ftgs(x)
        # x: [B, C, T, F]
        masks = self.relu(self.mask_head(x)) # hell no 
        # masks: [B, 2, T, F]
        masks = masks.transpose(2, 3)
        # masks: [B, 2, F, T]
        return ?? 
