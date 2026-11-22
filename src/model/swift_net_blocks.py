import torch
import torchaudio.transforms as T
from torch import nn
from src.model.ftgs_blocks import DownsamplingBlock, RNNLSTMBlock, UpsamplingBlock


class AudioEncoderBlock(nn.Module):
    def __init__(self, out_channels, n_fft=1024, win_length=1024, hop_length=256):
        super().__init__()
        self.out_channels = out_channels
        self.spectrogram = T.Spectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            power=None,
        )
        self.conv = nn.Conv2d(3, out_channels, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(out_channels)
        self.activation = nn.PReLU(out_channels)

    def forward(self, mix):
        spectrum = self.spectrogram(mix)
        x = torch.stack(
            [spectrum.abs(), spectrum.real, spectrum.imag], dim=1
        ).transpose(2, 3)
        x = self.conv(x)
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.activation(x), spectrum


class AudioDecoderBlock(nn.Module):
    def __init__(self, n_fft=1024, win_length=1024, hop_length=256):
        super().__init__()
        self.inverse_spectrogram = T.InverseSpectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
        )

    def forward(self, separated_spectrum, length):
        return self.inverse_spectrogram(separated_spectrum, length=length)


def _correction_conv(kernel_size, groups=1, bias=True, zero_init=False):
    if (
        isinstance(kernel_size, bool)
        or not isinstance(kernel_size, int)
        or kernel_size < 1
        or kernel_size % 2 == 0
    ):
        raise ValueError("Correction kernel sizes must be positive odd integers")
    conv = nn.Conv2d(
        2,
        2,
        kernel_size=kernel_size,
        padding=kernel_size // 2,
        groups=groups,
        bias=bias,
    )
    conv._zero_init_correction = zero_init
    if zero_init:
        nn.init.zeros_(conv.weight)
        if conv.bias is not None:
            nn.init.zeros_(conv.bias)
    return conv


class AudioDecoderBlockWithComplexCorrection(AudioDecoderBlock):
    def __init__(
        self,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
        kernel_size=3,
        bias=True,
        zero_init=True,
    ):
        super().__init__(n_fft=n_fft, win_length=win_length, hop_length=hop_length)
        self.spectral_correction = _correction_conv(
            kernel_size, bias=bias, zero_init=zero_init
        )

    def forward(self, separated_spectrum, length):
        # separated_spectrum: [B, sources, F, T]
        B, sources, F, T = separated_spectrum.shape
        x = torch.stack([separated_spectrum.real, separated_spectrum.imag], dim=2)
        x = x.reshape(B * sources, 2, F, T)

        delta = self.spectral_correction(x).to(x.dtype)
        delta = torch.complex(delta[:, 0], delta[:, 1]).reshape(B, sources, F, T)
        corrected_spectrum = separated_spectrum + delta

        return super().forward(corrected_spectrum, length=length), corrected_spectrum


class AudioDecoderBlockLegacy(AudioDecoderBlock):
    def __init__(self, n_fft=1024, win_length=1024, hop_length=256):
        super().__init__(n_fft=n_fft, win_length=win_length, hop_length=hop_length)
        self.conv_in = nn.Conv2d(2, 32, 3, padding=1)
        self.prelu_in = nn.PReLU(32)
        self.conv_hidden = nn.Conv2d(32, 32, 3, padding=1)
        self.prelu_hidden = nn.PReLU(32)
        self.conv_out = nn.Conv2d(32, 2, 3, padding=1)
        self.conv_out._zero_init_correction = True
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, separated_spectrum, length):
        batch, sources, frequencies, frames = separated_spectrum.shape
        spectral = torch.stack([separated_spectrum.real, separated_spectrum.imag], dim=2)
        spectral = spectral.reshape(batch * sources, 2, frequencies, frames)

        hidden = self.prelu_in(self.conv_in(spectral))
        hidden = self.prelu_hidden(self.conv_hidden(hidden))
        delta = self.conv_out(hidden).to(spectral.dtype)
        delta = torch.complex(delta[:, 0], delta[:, 1]).reshape_as(separated_spectrum)
        corrected_spectrum = separated_spectrum.contiguous() + delta

        return super().forward(corrected_spectrum, length=length), corrected_spectrum


class _ComplexCorrectionResidualBlock(nn.Module):
    def __init__(
        self,
        kernel_size=3,
        output_kernel_size=3,
        activation="prelu",
        bias=True,
        zero_init=True,
    ):
        super().__init__()
        # Mix real/imag first; output_conv processes the two channels independently.
        self.input_conv = _correction_conv(kernel_size, bias=bias)
        activations = {
            "prelu": lambda: nn.PReLU(num_parameters=2),
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
        }
        if activation not in activations:
            raise ValueError(
                f"Unknown correction activation: {activation}; choose from {tuple(activations)}"
            )
        self.activation = activations[activation]()
        self.output_conv = _correction_conv(
            output_kernel_size, groups=2, bias=bias, zero_init=zero_init
        )

    def forward(self, x):
        delta = self.output_conv(self.activation(self.input_conv(x)))
        return x + delta.to(x.dtype)


class AudioDecoderBlockWithComplexCorrectionFancy(AudioDecoderBlock):
    """Apply k residual blocks with mixed then channelwise convolutions, then iSTFT."""

    def __init__(
        self,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
        k=1,
        kernel_size=3,
        output_kernel_size=3,
        activation="prelu",
        bias=True,
        zero_init=True,
    ):
        super().__init__(n_fft=n_fft, win_length=win_length, hop_length=hop_length)
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError("k must be a non-negative integer")
        self.spectral_correction = nn.Sequential(
            *[
                _ComplexCorrectionResidualBlock(
                    kernel_size, output_kernel_size, activation, bias, zero_init
                )
                for _ in range(k)
            ]
        )

    def forward(self, separated_spectrum, length):
        # separated_spectrum: [B, sources, F, T]
        B, sources, F, T = separated_spectrum.shape
        x = torch.stack([separated_spectrum.real, separated_spectrum.imag], dim=2)
        x = x.reshape(B * sources, 2, F, T)
        x = self.spectral_correction(x)
        corrected_spectrum = torch.complex(x[:, 0], x[:, 1]).reshape(B, sources, F, T)
        return super().forward(corrected_spectrum, length=length), corrected_spectrum


class LightVidBlock(nn.Module):
    def __init__(self, in_channels=512, hidden_channels=128, normalization="layernorm"):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.proj_in = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)
        self.rnn = RNNLSTMBlock(
            input_size=hidden_channels,
            hidden_size=hidden_channels,
            normalization=normalization,
            bidirectional=False,
        )
        self.proj_out = nn.Conv1d(hidden_channels, in_channels, kernel_size=1)

    def forward(self, x):
        # x: [B, C, T]
        skip = x
        x = self.conv(x)
        x = self.proj_in(x)
        x = self.rnn(x.transpose(1, 2))
        x = self.proj_out(x.transpose(1, 2))
        return x + skip


class FTGSBlockWrapper(nn.Module):
    """Repeat a sequence of independent FTGS blocks N times, sharing across passes."""

    def __init__(
        self,
        in_channels,
        out_channels,
        N=1,
        N_blocks=1,
        learnable_residual=False,
        residual_init=1.0,
        **block_kwargs,
    ):
        super().__init__()
        self.N = N
        self.N_blocks = N_blocks
        # One scalar per physical block, shared across all N passes.
        if learnable_residual:
            self.residual_weights = nn.Parameter(
                torch.full((N_blocks,), float(residual_init))
            )
        else:
            self.register_parameter("residual_weights", None)
        self.blocks = nn.ModuleList(
            FTGSBlock(in_channels, out_channels, **block_kwargs)
            for _ in range(N_blocks)
        )

    def forward(self, x):
        for _ in range(self.N):
            for i, block in enumerate(self.blocks):
                residual = block(x)
                if self.residual_weights is not None:
                    residual = self.residual_weights[i].to(residual.dtype) * residual
                x = x + residual
        return x


class FTGSBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        freq_kernel_size=8,
        freq_hidden_size=32,
        time_hidden_size=64,
        normalization="layernorm",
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
            normalization=normalization,
            bidirectional=True,
        )
        self.freq_fold = nn.ConvTranspose1d(
            2 * freq_hidden_size, out_channels, kernel_size=freq_kernel_size
        )
        self.time_rnn = RNNLSTMBlock(
            input_size=out_channels,
            hidden_size=time_hidden_size,
            normalization=normalization,
            bidirectional=False,
        )
        self.time_fold = nn.Linear(time_hidden_size, out_channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=out_channels,
            num_heads=4,
            batch_first=True,
        )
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
        x = x.reshape(
            B * T_2, F_2 - self.freq_kernel_size + 1, C * self.freq_kernel_size
        )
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
        x = x.permute(0, 3, 2, 1).reshape(B * F_2, T_2, C)
        x, _ = self.attention(
            x,
            x,
            x,
            need_weights=False,
        )
        x = x.reshape(B, F_2, T_2, C)
        x = x.permute(0, 3, 2, 1)
        x = self.upsample(x, upsample_size)
        return x
