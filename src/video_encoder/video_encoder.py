from pathlib import Path

import gdown
import torch
from torch import nn

from lipreading.model import Lipreading


class VideoFeatureExtractor(nn.Module):
    def __init__(self, checkpoint_path="data/pretrained/resnet18_mstcn_video.pth", device="cpu"):
        super().__init__()
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            gdown.download(
                id="1vqMpxZ5LzJjg50HlZdj_QFJGm2gQmDUD",
                output=str(checkpoint_path),
            )

        self.model = Lipreading(
            relu_type="swish",
            extract_feats=True,
            tcn_options={
                "num_layers": 4,
                "kernel_size": [3, 5, 7],
                "dropout": 0.2,
                "dwpw": False,
                "width_mult": 1,
            },
        ).to(device)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.requires_grad_(False)
        self.model.eval()

    def forward(self, frames):
        # frames: [T, 96, 96]
        device = next(self.model.parameters()).device
        frames = frames[:, 4:92, 4:92]
        frames = frames.to(device=device, dtype=torch.float32)
        frames = (frames / 255.0 - 0.421) / 0.165 # normalization from authors 

        x = frames.unsqueeze(0).unsqueeze(0)
        # x: [1, 1, T, 88, 88]
        features = self.model(x, lengths=[frames.shape[0]])
        return features.squeeze(0).cpu()
