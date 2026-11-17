import torch
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel

from src.model.swift_net_blocks import AudioDecoderBlock, AudioEncoderBlock, FTGSBlock


class SwiftNetConfig(PreTrainedConfig):
    model_type = "swiftnet"

    def __init__(
        self,
        N=6,
        in_channels=64,
        out_channels=64,
        freq_kernel_size=8,
        freq_hidden_size=32,
        time_hidden_size=64,
        normalization="layernorm",
        n_sources=2,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.N = N
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.freq_kernel_size = freq_kernel_size
        self.freq_hidden_size = freq_hidden_size
        self.time_hidden_size = time_hidden_size
        self.normalization = normalization
        self.n_sources = n_sources
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length


class SwiftNet(PreTrainedModel):
    config_class = SwiftNetConfig

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        N = config.N
        in_channels = config.in_channels
        out_channels = config.out_channels
        freq_kernel_size = config.freq_kernel_size
        freq_hidden_size = config.freq_hidden_size
        time_hidden_size = config.time_hidden_size
        normalization = config.normalization
        n_sources = config.n_sources
        n_fft = config.n_fft
        win_length = config.win_length
        hop_length = config.hop_length

        self.n_sources = n_sources
        self.audio_encoder = AudioEncoderBlock(
            in_channels,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
        )
        self.audio_decoder = AudioDecoderBlock(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
        )

        self.ftgs = nn.Sequential()
        self.first_ftgs = FTGSBlock(
            in_channels,
            out_channels,
            freq_kernel_size,
            freq_hidden_size,
            time_hidden_size,
            normalization=normalization,
        )
        for _ in range(N - 1):
            self.ftgs.append(
                FTGSBlock(
                    out_channels,
                    out_channels,
                    freq_kernel_size,
                    freq_hidden_size,
                    time_hidden_size,
                    normalization=normalization,
                )
            )
        self.mask_head = nn.Conv2d(out_channels, 2 * n_sources, 1)
        self.debug_block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.PReLU(),
        )
        self.post_init()

    def forward(self, mix, video_features=None, **batch):
        x, spectrum = self.audio_encoder(mix)
        # x: [B, in_channels, T, F]
        # x = self.debug_block(x)
        x = self.first_ftgs(x)
        # place for SAF and lightvid
        # x = self.ftgs(x)
        for block in self.ftgs:
            x = x + block(x)
        # x: [B, C, T, F]
        mask_parts = self.mask_head(x)  # hell no
        B, _, T, F = mask_parts.shape
        mask_parts = mask_parts.reshape(B, self.n_sources, 2, T, F)
        masks = torch.complex(mask_parts[:, :, 0], mask_parts[:, :, 1])
        # masks: [B, n_sources, T, F]
        masks = masks.transpose(2, 3)
        # masks: [B, n_sources, F, T]
        separated_spectrum = spectrum.unsqueeze(1) * masks
        reconstructed = self.audio_decoder(separated_spectrum, length=mix.shape[-1])

        return {
            "reconstructed": reconstructed,
            "input_audio": mix,
            "separated_spectrum": separated_spectrum,
            "input_spectrum": spectrum,
        }
