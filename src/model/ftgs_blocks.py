from torch import Tensor, nn
from torch.nn import functional as F


class DownsamplingBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2)

    def forward(self, x):
        return self.downsample(x)


class UpsamplingBlock(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, output_size):
        return F.interpolate(x, size=output_size, mode="nearest")


class RNNLSTMBlock(nn.Module):
    def __init__(
        self, input_size, hidden_size, normalization="batchnorm", bidirectional=True
    ):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.normalization = normalization
        output_size = hidden_size * (2 if bidirectional else 1)
        if normalization == "batchnorm":
            self.norm = nn.BatchNorm1d(output_size)
        elif normalization == "layernorm":
            self.norm = nn.LayerNorm(output_size)
        else:
            self.norm = nn.Identity()

    def forward(self, x):
        x, _ = self.rnn(x)

        if self.normalization == "batchnorm":
            x = x.transpose(1, 2)  # bn takes (B, H, L)
            x = self.norm(x)
            x = x.transpose(1, 2)
        else:
            x = self.norm(x)

        return x
