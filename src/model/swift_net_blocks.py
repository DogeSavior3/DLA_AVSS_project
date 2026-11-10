from torch import nn
from src.model.ftgs_blocks import DownsamplingBlock, RNNLSTMBlock, UpsamplingBlock


class FTGSBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        freq_kernel_size=8,
        freq_hidden_size=32,
        time_hidden_size=64,
    ):
        super().__init__()
        self.freq_kernel_size = freq_kernel_size
        self.downsample = DownsamplingBlock(in_channels, out_channels)
        self.freq_unfold = nn.Unfold(
            kernel_size=(1, freq_kernel_size),
            stride=1,
        )
        self.freq_rnn = RNNLSTMBlock(
            input_size=out_channels * freq_kernel_size,
            hidden_size=freq_hidden_size,
            normalization="layernorm",
            bidirectional=True,
        )
        self.freq_fold = nn.ConvTranspose1d(
            2 * freq_hidden_size, out_channels, kernel_size=freq_kernel_size
        )
        self.time_rnn = RNNLSTMBlock(
            input_size=out_channels,
            hidden_size=time_hidden_size,
            normalization="layernorm",
            bidirectional=False,
        )
        self.time_fold = nn.Linear(time_hidden_size, out_channels)
        self.upsample = UpsamplingBlock()

    def forward(self, x):
        # x: [B, C, T, F]
        upsample_size = x.shape[-2:]
        x = self.downsample(x)
        skip = x
        # x: [B, C, T_2, F_2]
        B, C, T_2, F_2 = x.shape
        x = self.freq_unfold(x)
        # x: [B, C * K, T_2 * (F_2 - K + 1)]
        x = x.transpose(1, 2)  
        # x: [B, T_2 * (F_2 - K + 1), C * K]
        x = x.reshape(B * T_2, F_2 - self.freq_kernel_size + 1, C * self.freq_kernel_size) 
        x = self.freq_rnn(x)
        # x: [B * T_2, (F_2 - K + 1), 2 * hidden].
        x = x.transpose(1, 2)  
        x = self.freq_fold(x)
        # x: [B * T_2, C, F_2].
        x = x.reshape(B, T_2, C, F_2).transpose(1, 2)
        # x: [B, C, T_2, F_2]
        x = x + skip 
        skip = x
        x = x.permute(0, 3, 2, 1).reshape(B * F_2, T_2, C)
        # x: [B * F_2, T_2, C]
        x = self.time_rnn(x)
        # x: [B * F_2, T_2, hidden]
        x = self.time_fold(x)
        x = x.transpose(1, 2)
        x = x.reshape(B, F_2, C, T_2).permute(0, 2, 3, 1)
        x = x + skip
        x = self.upsample(x, upsample_size)
        return x


        
        
