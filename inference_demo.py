import sys
from pathlib import Path

import hydra
import soundfile as sf
import torch
from transformers import AutoModel

from src.model import register_models
from src.utils.demo_video import prepare_demo
from src.utils.io_audio import load_audio
from src.utils.io_utils import ROOT_PATH
from src.utils.io_video import load_video


def load_demo_model(checkpoint, subfolder=""):
    register_models()
    model, info = AutoModel.from_pretrained(
        checkpoint,
        subfolder=subfolder,
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        if info.get(key):
            raise ValueError(f"Checkpoint is incompatible: {key}: {info[key]}")
    if not model.config.use_video_features or model.config.n_sources != 2:
        raise ValueError("The demo requires an audiovisual checkpoint for two sources.")
    return model.eval()


def load_video_extractor(checkpoint, device):
    lipreading = str(ROOT_PATH / "third_party/lipreading")
    if lipreading not in sys.path:
        sys.path.insert(0, lipreading)
    from src.video_encoder.video_encoder import VideoFeatureExtractor

    return VideoFeatureExtractor(checkpoint, device=device)


def run_demo(config):
    data_dir = Path(config.data_dir).resolve()
    mix, sample_rate = load_audio(
        str(data_dir / "audio/train/mix/speaker1_speaker2.wav")
    )
    mouths = [data_dir / "mouths" / f"speaker{i}.npz" for i in (1, 2)]
    if not all(path.is_file() for path in mouths):
        prepare_demo(data_dir)

    settings = config.inferencer
    device = settings.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_demo_model(settings.from_pretrained, settings.subfolder or "").to(
        device
    )
    extractor = load_video_extractor(settings.video_checkpoint, device)
    with torch.inference_mode():
        features = torch.stack([extractor(load_video(str(p))) for p in mouths])
        waveforms = (
            model(
                mix=mix.unsqueeze(0).to(device),
                video_features=features.unsqueeze(0).to(device),
            )["reconstructed"][0]
            .float()
            .cpu()
            .numpy()
        )

    output_dir = Path(config.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = tuple(output_dir / f"output{i}.wav" for i in (1, 2))
    for path, waveform in zip(outputs, waveforms, strict=True):
        sf.write(path, waveform, sample_rate, subtype="FLOAT")
    return outputs


@hydra.main(version_base=None, config_path="src/configs", config_name="inference_demo")
def main(config):
    for path in run_demo(config):
        print(path)


if __name__ == "__main__":
    main()
