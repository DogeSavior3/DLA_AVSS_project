import torch
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel

from src.model.fusion.saf import SAFBlock
from src.model.swift_net_blocks import (
    AudioDecoderBlock,
    AudioDecoderBlockWithComplexCorrection,
    AudioDecoderBlockWithComplexCorrectionFancy,
    AudioDecoderBlockLegacy,
    AudioEncoderBlock,
    FTGSBlockWrapper,
    LightVidBlock,
)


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
        use_video_features=False,
        video_hidden_size=128,
        video_normalization=None,
        audio_decoder=None,
        first_ftgs=None,
        shared_ftgs=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.N = N
        self.first_ftgs = (
            dict(first_ftgs) if first_ftgs is not None else {"N": 1, "N_blocks": 1}
        )
        self.shared_ftgs = (
            dict(shared_ftgs)
            if shared_ftgs is not None
            else {"N": N - 1, "N_blocks": 1}
        )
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
        self.use_video_features = use_video_features
        self.video_hidden_size = video_hidden_size
        self.video_normalization = video_normalization
        self.audio_decoder = (
            audio_decoder if audio_decoder is not None else {"type": "simple"}
        )


class SwiftNet(PreTrainedModel):
    config_class = SwiftNetConfig

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)

        self.audio_encoder = AudioEncoderBlock(
            config.in_channels,
            n_fft=config.n_fft,
            win_length=config.win_length,
            hop_length=config.hop_length,
        )
        decoder_config = dict(config.audio_decoder)
        decoder_type = decoder_config.pop("type", "simple")
        decoders = {
            "none": AudioDecoderBlock,
            "simple": AudioDecoderBlockWithComplexCorrection,
            "fancy": AudioDecoderBlockWithComplexCorrectionFancy,
            "legacy_3conv": AudioDecoderBlockLegacy,
        }
        if decoder_type not in decoders:
            raise ValueError(
                f"Unknown audio_decoder.type: {decoder_type}; choose from {tuple(decoders)}"
            )
        # Each decoder keeps its own parameter set, so switching type needs no cleanup.
        decoder_params = dict(decoder_config.pop(decoder_type, {}))
        unknown_keys = decoder_config.keys() - decoders.keys()
        if unknown_keys:
            raise ValueError(f"Unknown audio_decoder keys: {sorted(unknown_keys)}")
        self.audio_decoder = decoders[decoder_type](
            n_fft=config.n_fft,
            win_length=config.win_length,
            hop_length=config.hop_length,
            **decoder_params,
        )

        self.first_ftgs = FTGSBlockWrapper(
            config.in_channels,
            config.out_channels,
            freq_kernel_size=config.freq_kernel_size,
            freq_hidden_size=config.freq_hidden_size,
            time_hidden_size=config.time_hidden_size,
            normalization=config.normalization,
            **config.first_ftgs,
        )
        self.shared_ftgs = FTGSBlockWrapper(
            config.out_channels,
            config.out_channels,
            freq_kernel_size=config.freq_kernel_size,
            freq_hidden_size=config.freq_hidden_size,
            time_hidden_size=config.time_hidden_size,
            normalization=config.normalization,
            **config.shared_ftgs,
        )
        if config.use_video_features:
            self.lightvid = LightVidBlock(
                hidden_channels=config.video_hidden_size,
                normalization=config.video_normalization or config.normalization,
            )
            self.saf = SAFBlock(audio_channels=config.out_channels)

        mask_sources = 1 if config.use_video_features else config.n_sources
        self.mask_head = nn.Conv2d(config.out_channels, 2 * mask_sources, 1)
        self.debug_block = nn.Sequential(
            nn.Conv2d(
                config.in_channels,
                config.out_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.PReLU(),
        )
        self.post_init()

    def _init_weights(self, module):
        if getattr(module, "_zero_init_correction", False):
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        else:
            super()._init_weights(module)

    def forward(self, mix, video_features=None, **batch):
        B = mix.shape[0]
        x, spectrum = self.audio_encoder(mix)
        x = self.first_ftgs(x)
        # x: [B, C, T, F]

        if self.config.use_video_features:
            video = video_features.flatten(0, 1).transpose(1, 2)
            # video: [2B, Cv, Tv]
            video = self.lightvid(video)

            x = x.repeat_interleave(self.config.n_sources, dim=0)
            # x: [2B, C, T, F]
            x = self.saf(x, video)

        x = self.shared_ftgs(x)

        mask_parts = self.mask_head(x)
        _, _, T, F = mask_parts.shape
        mask_parts = mask_parts.reshape(B, self.config.n_sources, 2, T, F)
        masks = torch.complex(mask_parts[:, :, 0], mask_parts[:, :, 1])
        masks = masks.transpose(2, 3)
        # masks: [B, 2, F, T]
        separated_spectrum = spectrum.unsqueeze(1) * masks
        decoded = self.audio_decoder(separated_spectrum, length=mix.shape[-1])
        if isinstance(decoded, tuple):
            reconstructed, corrected_spectrum = decoded
        else:
            reconstructed, corrected_spectrum = decoded, separated_spectrum

        return {
            "reconstructed": reconstructed,
            "input_audio": mix,
            "separated_spectrum": corrected_spectrum,
            "input_spectrum": spectrum,
        }
